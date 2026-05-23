from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import shutil, uuid, os
from src.ensemble import ensemble_predict

app = FastAPI(
    title="Cattle & Buffalo Breed Recognition API",
    description="Upload an image to identify cattle or buffalo breed",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

UPLOAD_DIR = "tmp_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.get("/")
def root():
    return {"message": "Cattle Breed Recognition API is running!"}

@app.get("/breeds")
def get_breeds():
    return {
        "breeds": [
            "gir", "murrah_buffalo", "sahiwal",
            "nili_ravi", "tharparkar", "surti_buffalo"
        ]
    }

@app.post("/predict")
async def predict_breed(
    file: UploadFile = File(...),
    use_openai: bool = True
):
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "Only image files are accepted")

    tmp_path = f"{UPLOAD_DIR}/{uuid.uuid4()}.jpg"
    try:
        with open(tmp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        result = ensemble_predict(tmp_path, use_openai=use_openai)
        return {
            "status":     "success",
            "filename":   file.filename,
            "breed":      result["breed"],
            "confidence": result["confidence"],
            "all_scores": result["all_scores"],
            "openai":     result["openai"]
        }
    except Exception as e:
        raise HTTPException(500, f"Prediction failed: {str(e)}")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)