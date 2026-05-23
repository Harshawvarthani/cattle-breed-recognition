from ultralytics import YOLO
import mlflow
import os

def train_yolo(data_yaml: str = "data/annotations/dataset.yaml",
               epochs: int = 100,
               model_size: str = "yolov8m.pt"):

    mlflow.set_experiment("yolov8-cattle-detection")

    with mlflow.start_run():
        model = YOLO(model_size)

        results = model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=640,
            batch=16,
            augment=True,
            mosaic=1.0,
            mixup=0.15,
            degrees=15,
            flipud=0.3,
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            optimizer="AdamW",
            lr0=0.001,
            patience=20,
            project="models/yolov8",
            name="cattle_v1",
            exist_ok=True
        )

        metrics = results.results_dict
        mlflow.log_param("model",  model_size)
        mlflow.log_param("epochs", epochs)
        mlflow.log_metric("mAP50",    metrics.get("metrics/mAP50(B)",    0))
        mlflow.log_metric("mAP50-95", metrics.get("metrics/mAP50-95(B)", 0))
        mlflow.log_metric("precision",metrics.get("metrics/precision(B)", 0))
        mlflow.log_metric("recall",   metrics.get("metrics/recall(B)",    0))

        print(f"Training complete! mAP50: {metrics.get('metrics/mAP50(B)', 0):.4f}")

    return model

if __name__ == "__main__":
    train_yolo()