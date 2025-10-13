import os
import glob
import random
import time
import csv
from pathlib import Path
from copy import deepcopy

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import matplotlib.pyplot as plt
import torchvision.transforms as T
from PIL import Image

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

from torchmetrics.classification import Accuracy, F1Score, FBetaScore, AUROC
import torchxrayvision as xrv
from tqdm import tqdm


# ================== Configuration ==================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🧠 Using device: {device}")

CLASS_NAMES = ["COVID", "Non-COVID", "Normal"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)

BASE_PATH = Path("/content/data/histogram_/7histogram") 
BATCH_SIZE = 32
NUM_WORKERS = 4
PIN_MEMORY = True
IMG_SIZE = 224
CSV_LOG = "training_log.csv"

# ========== Dataset Definition ==========
def list_files(split):
    files, labels = [], []
    for cls in CLASS_NAMES:
        pattern = BASE_PATH / cls / "images" / split / "*.npy"
        matched = glob.glob(str(pattern))
        files.extend(matched)
        labels.extend([CLASS_TO_IDX[cls]] * len(matched))
    return files, labels


class NpyXrayDataset(Dataset):
    """Custom Dataset for loading .npy X-ray images with augmentations.
    Args:
        files (list): List of file paths to .npy images.
        labels (list): Corresponding list of integer labels.
        augment (bool): Whether to apply data augmentations.
    """


    def __init__(self, files, labels, augment=False):
        self.files = files
        self.labels = labels
        self.augment = augment

        # Advanced augmentations using torchvision
        self.strong_aug = T.Compose([
            T.RandomRotation(15),
            T.RandomAffine(degrees=10, translate=(0.05, 0.05)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(brightness=0.3, contrast=0.3),
            T.RandomResizedCrop(224, scale=(0.9, 1.1)),
            T.ToTensor()
        ])

    def __len__(self):
        return len(self.files)

    def _augment_basic(self, img):
        """Legacy augmentation: flip + small rotation"""
        if random.random() < 0.5:
            img = np.ascontiguousarray(np.fliplr(img))
        if random.random() < 0.5:
            angle = random.uniform(-5, 5)
            h, w = img.shape
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
            img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR)
        return img

    def __getitem__(self, idx):
        path = self.files[idx]
        label = self.labels[idx]

        # Load npy file
        img = np.load(path).astype(np.float32)
        if img.ndim == 3:
            img = img[..., 0]

        # Resize
        img = cv2.resize(img, (224, 224))

        # Optional: basic augmentation
        if self.augment and random.random() < 0.5:
            img = self._augment_basic(img)

        # # Normalize dynamically to [-1024, 1024]
        # if img.max() <= 1.1:  # immagini in [0,1]
        #     img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        #     img = img * 2048.0 - 1024.0

        img = np.clip(img, 0, 1) # Ensure in [0,1]

        # Apply strong augmentations (torchvision pipeline)
        if self.augment:
            img_pil = Image.fromarray(
                ((img - img.min()) / (img.max() - img.min() + 1e-8) * 255).astype(np.uint8)
            )
            img_pil = img_pil.convert("L")  # Convert to grayscale
            img = self.strong_aug(img_pil)  # [1, H, W]
            # Map from [0,1] → [-1024,1024]
            img = img * 2048.0 - 1024.0
        else:
            img = torch.tensor(img).unsqueeze(0).float()  # [1, H, W]
            # Map from [0,1] → [-1024,1024]
            img = img * 2048.0 - 1024.0


        return img, label

# ========== Data Loaders ==========
train_files, train_labels = list_files("Train")
val_files, val_labels = list_files("Val")
test_files, test_labels = list_files("Test")

train_ds = NpyXrayDataset(train_files, train_labels, augment=True)
val_ds = NpyXrayDataset(val_files, val_labels)
test_ds = NpyXrayDataset(test_files, test_labels)

loader_args = dict(batch_size=BATCH_SIZE, pin_memory=PIN_MEMORY, num_workers=NUM_WORKERS)
train_loader = DataLoader(train_ds, shuffle=True, **loader_args)
val_loader = DataLoader(val_ds, shuffle=False, **loader_args)
test_loader = DataLoader(test_ds, shuffle=False, **loader_args)

# ========== Model Setup ==========
model = xrv.models.DenseNet(weights="densenet121-res224-all")
model.op_threshs = None
model.classifier = nn.Linear(model.classifier.in_features, NUM_CLASSES)
model = model.to(device)
print(f"Total parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

# ========== Loss, Optimizer, Metrics ==========
class_weights = compute_class_weight("balanced", classes=np.unique(train_labels), y=train_labels)
class_weights = torch.tensor(class_weights, dtype=torch.float32, device=device)

class_weights = class_weights ** 1.2 # Slightly amplify class weights
print("📊 Class weights:", class_weights.cpu().numpy())


criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.Adam(model.parameters(), lr=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

acc_metric = Accuracy(task="multiclass", num_classes=NUM_CLASSES).to(device)
f1_metric = F1Score(task="multiclass", num_classes=NUM_CLASSES, average="macro").to(device)
f2_metric = FBetaScore(task="multiclass", num_classes=NUM_CLASSES, beta=2.0, average="macro").to(device)
auroc_metric = AUROC(task="multiclass", num_classes=NUM_CLASSES).to(device)

# ========== CSV Logger Initialization ==========
with open(CSV_LOG, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(["epoch", "train_loss", "train_acc", "train_f1", "val_loss", "val_acc", "val_f1", "val_auroc"])

# ========== Training Loop ==========
EPOCHS = 25
PATIENCE = 5
best_loss = float("inf")
epochs_no_improve = 0
best_model = None

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    acc_metric.reset(); f1_metric.reset(); f2_metric.reset(); auroc_metric.reset()

    for x, y in tqdm(train_loader, desc=f"Epoch {epoch} [Train]"):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()

        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        preds = torch.softmax(logits, dim=1)
        acc_metric.update(preds, y)
        f1_metric.update(preds, y)
        f2_metric.update(preds, y)
        auroc_metric.update(preds, y)

    train_loss = total_loss / len(train_loader.dataset)
    train_acc = acc_metric.compute().item()
    train_f1 = f1_metric.compute().item()

    # Validation phase
    model.eval()
    total_val_loss = 0.0
    acc_metric.reset(); f1_metric.reset(); f2_metric.reset(); auroc_metric.reset()
    with torch.no_grad():
        for x, y in tqdm(val_loader, desc=f"Epoch {epoch} [Val]"):
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_val_loss += loss.item() * x.size(0)

            preds = torch.softmax(logits, dim=1)
            acc_metric.update(preds, y)
            f1_metric.update(preds, y)
            f2_metric.update(preds, y)
            auroc_metric.update(preds, y)

    val_loss = total_val_loss / len(val_loader.dataset)
    val_acc = acc_metric.compute().item()
    val_f1 = f1_metric.compute().item()
    val_auroc = auroc_metric.compute().item()

    # Log metrics
    with open(CSV_LOG, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([epoch, train_loss, train_acc, train_f1, val_loss, val_acc, val_f1, val_auroc])

    print(f"Epoch {epoch:02d} | Train loss: {train_loss:.4f} acc: {train_acc:.3f} f1: {train_f1:.3f} | "
          f"Val loss: {val_loss:.4f} acc: {val_acc:.3f} f1: {val_f1:.3f} auroc: {val_auroc:.3f}")

    scheduler.step(val_loss)
    if val_loss < best_loss:
        best_loss = val_loss
        best_model = deepcopy(model.state_dict())
        epochs_no_improve = 0
        torch.save(best_model, "densenet121_v2.pt")
        print("✅ Model improved and saved.")
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= PATIENCE:
            print("⏹️ Early stopping triggered.")
            break

# ========== Final Save to Google Drive ==========
# drive_path = "/content/drive/MyDrive/DataSciencetest_project/densenet121_v2.pt"
# if os.path.exists("/content/drive/MyDrive/DataSciencetest_project"):
#     torch.save(best_model, drive_path)
#     print(f"☁️ Best model also saved to Google Drive at: {drive_path}")
# else:
#     print("⚠️ Google Drive not mounted, saved only locally.")

# print("🏁 Script completed.")
# ========== Final Save to Google Drive ==========
import shutil

drive_dir = "/content/drive/MyDrive/DataSciencetest_project"
model_path = f"{drive_dir}/densenet121_v2.pt"
csv_local = CSV_LOG
csv_drive = f"{drive_dir}/training_log.csv"

if os.path.exists(drive_dir):
    # 1️⃣ Save the best model
    torch.save(best_model, model_path)
    print(f"☁️ Best model saved to Google Drive at: {model_path}")

    # 2️⃣ Also copy the CSV with metrics
    if os.path.exists(csv_local):
        shutil.copy(csv_local, csv_drive)
        print(f"📈 Training log copied to Drive at: {csv_drive}")
    else:
        print("⚠️ CSV log file not found locally. Skipping copy.")
else:
    print("⚠️ Google Drive not mounted or folder missing. Saved only locally.")

print("🏁 Script completed.")


# ========== Evaluation ==========
model.load_state_dict(best_model)
model.eval()
y_true, y_pred = [], []
with torch.no_grad():
    for x, y in tqdm(test_loader, desc="Testing"):
        x = x.to(device)
        logits = model(x)
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        y_pred.extend(preds)
        y_true.extend(y.numpy())

print("\n=== Test Results ===")
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

cm = confusion_matrix(y_true, y_pred)
cmn = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
plt.imshow(cmn, cmap='Blues')
plt.title("Confusion Matrix")
plt.colorbar()
plt.xticks(np.arange(NUM_CLASSES), CLASS_NAMES, rotation=45)
plt.yticks(np.arange(NUM_CLASSES), CLASS_NAMES)
plt.tight_layout()
plt.show()
