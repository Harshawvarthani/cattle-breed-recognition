import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
import mlflow
import os

BREEDS     = ["gir", "murrah_buffalo", "sahiwal", "nili_ravi", "tharparkar", "surti_buffalo"]
NUM_CLASSES = len(BREEDS)
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((300, 300)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.1),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    val_tf = transforms.Compose([
        transforms.Resize((300, 300)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    return train_tf, val_tf

def train(data_dir: str = "data/processed", epochs: int = 50):
    train_tf, val_tf = get_transforms()

    train_ds = datasets.ImageFolder(f"{data_dir}/train/images", transform=train_tf)
    val_ds   = datasets.ImageFolder(f"{data_dir}/val/images",   transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,  num_workers=2)
    val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False, num_workers=2)

    model     = timm.create_model("efficientnet_b3", pretrained=True, num_classes=NUM_CLASSES)
    model     = model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_val_acc = 0.0
    os.makedirs("models/classifier", exist_ok=True)

    mlflow.set_experiment("efficientnet-cattle-classifier")
    with mlflow.start_run():
        mlflow.log_param("model",   "efficientnet_b3")
        mlflow.log_param("epochs",  epochs)
        mlflow.log_param("lr",      1e-4)

        for epoch in range(epochs):
            # --- Train ---
            model.train()
            train_loss, correct, total = 0, 0, 0
            for imgs, labels in train_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()
                outputs = model(imgs)
                loss    = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
                correct    += (outputs.argmax(1) == labels).sum().item()
                total      += labels.size(0)

            # --- Validate ---
            model.eval()
            val_correct, val_total = 0, 0
            with torch.no_grad():
                for imgs, labels in val_loader:
                    imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                    outputs      = model(imgs)
                    val_correct += (outputs.argmax(1) == labels).sum().item()
                    val_total   += labels.size(0)

            train_acc = correct    / total
            val_acc   = val_correct / val_total
            scheduler.step()

            mlflow.log_metric("train_acc", train_acc, step=epoch)
            mlflow.log_metric("val_acc",   val_acc,   step=epoch)
            mlflow.log_metric("train_loss",train_loss, step=epoch)

            print(f"Epoch {epoch+1}/{epochs} | "
                  f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(),
                           "models/classifier/efficientnet_b3_best.pt")
                print(f"  ✓ Best model saved (val_acc={val_acc:.4f})")

    print(f"Training complete! Best val accuracy: {best_val_acc:.4f}")

if __name__ == "__main__":
    train()