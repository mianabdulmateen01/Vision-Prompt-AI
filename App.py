import os
import io
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from PIL import Image
from google import genai

# -------------------------------
# 1. Load Environment Variables
# -------------------------------
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")

if not API_KEY:
    raise ValueError("❌ GOOGLE_API_KEY not found in .env file")

# -------------------------------
# 2. Configure Gemini Client
# -------------------------------
client = genai.Client(api_key=API_KEY)

# -------------------------------
# 3. Flask App Setup
# -------------------------------
app = Flask(__name__)

# -------------------------------
# 4. Home Route
# -------------------------------
@app.route("/")
def home():
    return render_template("index.html")

# -------------------------------
# 5. Generate Prompt Route
# -------------------------------
@app.route("/generate_prompt", methods=["POST"])
def generate_prompt():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    try:
        # --- Read & convert image ---
        image = Image.open(file.stream).convert("RGB")
        img_bytes_io = io.BytesIO()
        image.save(img_bytes_io, format="PNG")
        img_bytes = img_bytes_io.getvalue()

        # --- Gemini prompt ---
        instruction = (
            "You are an expert AI prompt engineer. "
            "Analyze this image and generate a highly detailed, professional prompt "
            "suitable for Midjourney, Stable Diffusion, or DALL·E. "
            "Include subject, style, lighting, camera angle, mood, and color palette. "
            "Return ONLY the raw prompt text."
        )

        # --- Call Gemini Multimodal API ---
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=[instruction, img_bytes]
        )

        return jsonify({"prompt": response.text})

    except Exception as e:
        # 🔴 Quota / API failure → Demo fallback
        print("❌ Gemini Error:", e)

        demo_prompt = (
            "Cinematic cyberpunk city at night, neon lights reflecting on wet streets, "
            "futuristic skyscrapers, dramatic lighting, ultra-detailed, high contrast, "
            "35mm lens, shallow depth of field, teal and magenta color palette, "
            "photorealistic, 8k quality"
        )

        return jsonify({
            "prompt": demo_prompt,
            "note": "Demo mode response (Gemini quota exceeded)"
        }), 200

# -------------------------------
# 6. Run App
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True)
