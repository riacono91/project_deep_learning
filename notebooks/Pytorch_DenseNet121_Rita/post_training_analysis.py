"""
📊 POST-TRAINING ANALYSIS AND VISUALIZATION
Performs a complete analysis after training the DenseNet121 model.
Make sure that:
    - The model file is saved in Google Drive
    - The CSV log file is available
    - The test data is in the BASE_PATH directory
"""

import torch
import torch.nn as nn
import torchxrayvision as xrv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2, random, os
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report
from torch.utils.data import Dataset, DataLoader

# =====================================================
# 🔧 CONFIGURATION
# =====================================================
drive_path = "/content/drive/MyDrive/DataSciencetest_project/densenet121_v2.pt"
csv_log_path = "/content/drive/MyDrive/DataSciencetest_project/training_log.csv"
BASE_PATH = Path("/content/data/histogram_/7histogram")
CATEGORIES = ["COVID", "Non-COVID", "Normal"]

# =====================================================
# 1️⃣ Load trained model
# =====================================================
device = "cuda" if torch.cuda.is_available() else "cpu"

print("🚀 Loading model from:", drive_path)
model = xrv.models.DenseNet(weights="densenet121-res224-all")
model.op_threshs = None
model.classifier = nn.Linear(model.classifier.in_features, len(CATEGORIES))
model.load_state_dict(torch.load(drive_path, map_location=device))
model = model.to(device)
model.eval()
print("✅ Model loaded on", device)
import pandas as pd
import matplotlib.pyplot as plt
import os

# =====================================================
# 2️⃣ Plot training curves (side by side)
# =====================================================
if os.path.exists(csv_log_path):
    log = pd.read_csv(csv_log_path)

    # Crea una figura con 1 riga e 2 colonne
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # --- Grafico 1: Loss ---
    axes[0].plot(log["epoch"], log["train_loss"], label="Train Loss")
    axes[0].plot(log["epoch"], log["val_loss"], label="Validation Loss")
    axes[0].set_title("Training vs Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    # --- Grafico 2: Accuracy ---
    axes[1].plot(log["epoch"], log["train_acc"], label="Train Accuracy")
    axes[1].plot(log["epoch"], log["val_acc"], label="Validation Accuracy")
    axes[1].set_title("Training vs Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig("/content/drive/MyDrive/DataSciencetest_project/plots/training_curves_side_by_side.png")
    plt.close()

else:
    print(f"⚠️ Log file not found at: {csv_log_path}")


# =====================================================
# 3️⃣ Show sample predictions
# =====================================================
def show_predictions_colored(model, split="Test", samples_per_class=4):
    fig, axs = plt.subplots(len(CATEGORIES), samples_per_class, figsize=(15, 8))

    for i, cls in enumerate(CATEGORIES):
        folder = BASE_PATH / cls / "images" / split
        files = list(folder.glob("*.npy"))
        if len(files) == 0:
            print(f"⚠️ No files found in {folder}")
            continue

        chosen = random.sample(files, min(samples_per_class, len(files)))

        for j, path in enumerate(chosen):
            img = np.load(path).astype(np.float32)
            if img.ndim == 3:
                img = img[..., 0]
            img_resized = cv2.resize(img, (224, 224))
            img_resized = np.clip(img_resized, 0, 1)
            tensor = torch.from_numpy(img_resized).unsqueeze(0).unsqueeze(0).float()
            tensor = tensor * 2048.0 - 1024.0   # same normalization as during training
            tensor = tensor.to(device)


            with torch.no_grad():
                pred = model(tensor)
                pred_class = torch.argmax(pred, dim=1).item()

            correct = (CATEGORIES[pred_class] == cls)
            color = "green" if correct else "red"
            axs[i, j].imshow(img_resized, cmap="gray")
            axs[i, j].axis("off")
            axs[i, j].set_title(f"True: {cls}\nPred: {CATEGORIES[pred_class]}",
                                color=color, fontsize=9)

    plt.suptitle(f"Predictions on {split} Set", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig("/content/drive/MyDrive/DataSciencetest_project/plots/sample_predictions.png")
    plt.close()


print("\n🎨 Displaying sample predictions...")
show_predictions_colored(model, split="Test", samples_per_class=4)

# =====================================================
# 4️⃣ Evaluate model on Test set
# =====================================================
print("\n🔍 Evaluating model on Test set...")

class NpyDataset(Dataset):
    def __init__(self, base_path, split):
        self.files, self.labels = [], []
        for i, cls in enumerate(CATEGORIES):
            cls_path = base_path / cls / "images" / split
            files = list(cls_path.glob("*.npy"))
            self.files += files
            self.labels += [i] * len(files)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = np.load(self.files[idx]).astype(np.float32)
        if img.ndim == 3:
            img = img[..., 0]
        img = cv2.resize(img, (224, 224))
        img = np.clip(img, 0, 1)  # ensure the values are in the correct range
        img = torch.tensor(img).unsqueeze(0).float()
        img = img * 2048.0 - 1024.0  # same preprocessing as during training
        return img, self.labels[idx]


test_ds = NpyDataset(BASE_PATH, "Test")
test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

y_true, y_pred = [], []
model.eval()
for x, y in test_loader:
    x = x.to(device)
    with torch.no_grad():
        preds = model(x)
    y_true.extend(y)
    y_pred.extend(torch.argmax(preds, 1).cpu().numpy())

# =====================================================
# 5️⃣ Confusion Matrix + Classification Report
# =====================================================
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 5))
# sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn',
#             xticklabels=CATEGORIES, yticklabels=CATEGORIES)
sns.heatmap(cm, annot=True, fmt='d', cmap='YlGnBu',
            xticklabels=CATEGORIES, yticklabels=CATEGORIES)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix on Test Set")
plt.savefig("/content/drive/MyDrive/DataSciencetest_project/plots/confusion_matrix_v1.png")
plt.close()


cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 5))
# sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn',
#             xticklabels=CATEGORIES, yticklabels=CATEGORIES)
sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn_r', center=1000, vmin=0, vmax=2100,
            xticklabels=CATEGORIES, yticklabels=CATEGORIES)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix on Test Set")
plt.savefig("/content/drive/MyDrive/DataSciencetest_project/plots/confusion_matrix_v2.png")
plt.close()


cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm, annot=True, fmt='d',
    cmap=sns.light_palette("seagreen", as_cmap=True),  # colori più soft
    xticklabels=CATEGORIES, yticklabels=CATEGORIES
)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix on Test Set")
plt.tight_layout()
plt.savefig("/content/drive/MyDrive/DataSciencetest_project/plots/confusion_matrix_soft.png")
plt.close()



print("\n📋 Classification Report:\n")
print(classification_report(y_true, y_pred, target_names=CATEGORIES))

print("\n🏁 Post-training analysis completed successfully.")
