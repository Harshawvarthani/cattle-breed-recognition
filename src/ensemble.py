import torch
import timm
import numpy as np
from torchvision import transforms
from ultralytics import YOLO
from PIL import Image
from src.openai_vision import ask_openai_vision
import os

BREEDS = ["gir", "murrah_buffalo", "sahiwal", "nili_ravi", "tharparkar", "surti_buffalo"]

YOLO_WEIGHT   = 0.40
CNN_WEIGHT    = 0.45
OPENAI_WEIGHT = 0.15

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_cnn_model():
    model = timm.create_model("efficientnet_b3",
                               pretrained=False,
                               num_classes=len(BREEDS))
    weights = "models/classifier/efficientnet_b3_best.pt"
    if os.path.exists(weights):
        model.load_state_dict(torch.load(weights, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    return model

def load_yolo_model():
    weights = "models/yolov8/cattle_v1/weights/best.pt"
    if os.path.exists(weights):
        return YOLO(weights)
    return None

def get_cnn_probs(model, image_path: str) -> dict:
    transform = transforms.Compose([
        transforms.Resize((300, 300)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    img    = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1).squeeze().cpu().tolist()

    return {breed: probs[i] for i, breed in enumerate(BREEDS)}

def get_yolo_probs(model, image_path: str) -> dict:
    probs = {breed: 0.0 for breed in BREEDS}
    if model is None:
        return probs

    results = model(image_path, verbose=False)
    if results and results[0].boxes:
        boxes = results[0].boxes
        for box in boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            if cls_id < len(BREEDS):
                if conf > probs[BREEDS[cls_id]]:
                    probs[BREEDS[cls_id]] = conf
    return probs

def ensemble_predict(image_path: str,
                     use_openai: bool = True) -> dict:
    cnn_model  = load_cnn_model()
    yolo_model = load_yolo_model()

    cnn_probs  = get_cnn_probs(cnn_model,  image_path)
    yolo_probs = get_yolo_probs(yolo_model, image_path)

    openai_result = {"breed": "unknown", "confidence": 0.0, "reason": ""}
    if use_openai and os.getenv("OPENAI_API_KEY"):
        openai_result = ask_openai_vision(image_path)

    # Weighted ensemble
    final_scores = {}
    for breed in BREEDS:
        openai_score = 1.0 if openai_result["breed"] == breed else 0.0
        final_scores[breed] = (
            CNN_WEIGHT    * cnn_probs[breed]  +
            YOLO_WEIGHT   * yolo_probs[breed] +
            OPENAI_WEIGHT * openai_score
        )

    best_breed      = max(final_scores, key=final_scores.get)
    best_confidence = final_scores[best_breed]

    return {
        "breed":       best_breed,
        "confidence":  round(best_confidence, 4),
        "all_scores":  {k: round(v, 4) for k, v in final_scores.items()},
        "cnn_probs":   {k: round(v, 4) for k, v in cnn_probs.items()},
        "yolo_probs":  {k: round(v, 4) for k, v in yolo_probs.items()},
        "openai":      openai_result
    }