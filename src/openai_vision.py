import base64
import openai
import os
from pathlib import Path

BREEDS = ["gir", "murrah_buffalo", "sahiwal", "nili_ravi", "tharparkar", "surti_buffalo"]

def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def ask_openai_vision(image_path: str) -> dict:
    try:
        client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        b64    = encode_image(image_path)

        ext      = Path(image_path).suffix.lower()
        mime     = "image/png" if ext == ".png" else "image/jpeg"

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime};base64,{b64}",
                            "detail": "high"
                        }
                    },
                    {
                        "type": "text",
                        "text": (
                            "You are an expert veterinarian and animal breed specialist.\n"
                            "Analyze this image and identify the cattle or buffalo breed.\n"
                            f"Choose ONLY from this list: {', '.join(BREEDS)}\n"
                            "Also give a confidence score between 0.0 and 1.0.\n"
                            "Reply in this exact format:\n"
                            "breed: <breed_name>\n"
                            "confidence: <score>\n"
                            "reason: <one short sentence>"
                        )
                    }
                ]
            }],
            max_tokens=100
        )

        text = response.choices[0].message.content.strip().lower()
        lines = {line.split(":")[0].strip(): line.split(":", 1)[1].strip()
                 for line in text.splitlines() if ":" in line}

        breed      = lines.get("breed", "unknown")
        confidence = float(lines.get("confidence", 0.5))
        reason     = lines.get("reason", "")

        if breed not in BREEDS:
            breed = "unknown"

        return {"breed": breed, "confidence": confidence, "reason": reason}

    except Exception as e:
        print(f"OpenAI Vision error: {e}")
        return {"breed": "unknown", "confidence": 0.0, "reason": str(e)}