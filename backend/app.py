# app.py — Pixelarc backend, Step 2: real AI upscaling
#
# Builds on what you already confirmed works: a Flask server that responds
# to /api/health. Now we add /api/upscale, which does the actual work.
#
# How this route works, in plain steps:
#   1. Phone sends an image file in the request
#   2. We save that image to a temporary file on disk
#   3. We run the Real-ESRGAN .exe as a subprocess (same as typing the
#      command yourself in PowerShell, but Python does it for us)
#   4. The .exe writes its result to another temporary file
#   5. We read that result file and send it back to the phone

from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import io, os, subprocess, tempfile, traceback, base64

app = Flask(__name__)
CORS(app)

# ── Paths to the Real-ESRGAN binary ─────────────────────────────────────
# Adjust BIN_DIR if your realesrgan-bin folder lives somewhere else
# relative to this file.
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
BIN_DIR     = os.path.join(BASE_DIR, "realesrgan-bin")
BINARY_PATH = os.path.join(BIN_DIR, "realesrgan-ncnn-vulkan.exe")
MODELS_DIR  = os.path.join(BIN_DIR, "models")

AI_AVAILABLE = os.path.exists(BINARY_PATH) and os.path.exists(MODELS_DIR)
print(f"  AI available: {AI_AVAILABLE}  (binary at {BINARY_PATH})")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "message": "Pixelarc backend is running",
        "ai_available": AI_AVAILABLE,
    })


@app.route("/api/upscale", methods=["POST"])
def upscale():
    # Step A: make sure an image was actually sent
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    if not AI_AVAILABLE:
        return jsonify({"error": "Real-ESRGAN binary not found on server"}), 500

    # The phone sends "scale" as form data (e.g. "2", "3", "4"). request.form
    # always gives us text, so we convert it to a number. If nothing was
    # sent, default to 2.
    requested_scale = int(request.form.get("scale", 2))

    try:
        # Step B: read the uploaded image into memory
        uploaded_file = request.files["image"]
        pil_image = Image.open(uploaded_file.stream).convert("RGB")

        # Step B.5: cap how large an image we'll feed to Real-ESRGAN.
        #
        # Why this exists: phone photos can be enormous (10,000+ pixels on
        # one side). At 4x scale, Real-ESRGAN would have to produce an
        # output many times larger still — easily 500+ million pixels for
        # a single very large photo. That's not a bug, it's just an
        # unreasonable amount of work, and it's what made the request hang
        # for a long time with no error: the .exe really was working, just
        # on something far bigger than intended.
        #
        # 1600px on the long edge keeps even a 4x output to a manageable
        # size, while still giving a real, visible upscale effect.
        MAX_DIM = 1600
        w, h = pil_image.size
        if max(w, h) > MAX_DIM:
            ratio = MAX_DIM / max(w, h)
            new_size = (int(w * ratio), int(h * ratio))
            pil_image = pil_image.resize(new_size, Image.LANCZOS)
            print(f"  Input was {w}x{h}, resized down to {new_size[0]}x{new_size[1]} before upscaling")
        w, h = pil_image.size  # update w,h to the (possibly resized) working size

        # Step C: write it to a temporary file, because the .exe needs an
        # actual file path on disk — it can't read from memory directly.
        tmp_in = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        tmp_out = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        tmp_in.close()
        tmp_out.close()
        pil_image.save(tmp_in.name)

        # Step D: build and run the command. Note "-s 4" is fixed — the
        # realesrgan-x4plus model only natively supports 4x. To get 2x or
        # 3x, we always run at 4x here, then resize the RESULT down to the
        # scale the user actually asked for (Step E.5 below). This still
        # looks better than a plain resize, because the fine detail the AI
        # added during the 4x pass carries through into the smaller image.
        command = [
            BINARY_PATH,
            "-i", tmp_in.name,
            "-o", tmp_out.name,
            "-s", "4",
            "-n", "realesrgan-x4plus",
            "-m", MODELS_DIR,
        ]
        print(f"  Running: {' '.join(command)}")

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=180,
            cwd=BIN_DIR,
        )

        if result.returncode != 0:
            raise RuntimeError(result.stderr or "Real-ESRGAN failed with no error message")

        # Step E: read the result file back into memory.
        result_image = Image.open(tmp_out.name).convert("RGB")

        # Step E.5: if the user asked for 2x or 3x (not 4x), resize the
        # AI's 4x output down to the size they actually wanted.
        if requested_scale != 4:
            target_size = (w * requested_scale, h * requested_scale)
            result_image = result_image.resize(target_size, Image.LANCZOS)

        # Step F: encode and send back to the phone.
        buffer = io.BytesIO()
        result_image.save(buffer, format="PNG")
        image_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

        os.unlink(tmp_in.name)
        os.unlink(tmp_out.name)

        return jsonify({
            "image": image_base64,
            "width": result_image.width,
            "height": result_image.height,
            "scale": requested_scale,
        })

    except Exception as e:
        print(traceback.format_exc())
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("🚀 Pixelarc backend starting on http://0.0.0.0:5000")
    app.run(debug=True, port=5000, host="0.0.0.0")