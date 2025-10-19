import torch
import torch.nn as nn
import torchxrayvision as xrv
from torchsummary import summary
from pathlib import Path
from contextlib import redirect_stdout

# === Percorsi ===
BASE_DIR = Path(__file__).resolve().parent  # cartella dello script
MODEL_PATH = BASE_DIR / "Results" / "densenet121_v2.pt"
SUMMARY_PATH = BASE_DIR / "Results" / "densenet121_summary.txt"

# === Definisci le stesse classi ===
NUM_CLASSES = 3

# === Ricrea l'architettura ===
model = xrv.models.DenseNet(weights="densenet121-res224-all")
model.op_threshs = None
model.classifier = nn.Linear(model.classifier.in_features, NUM_CLASSES)

# === Carica i tuoi pesi addestrati ===
state_dict = torch.load(MODEL_PATH, map_location="cpu")
model.load_state_dict(state_dict)

# === Salva il summary nel file .txt ===
with open(SUMMARY_PATH, "w") as f:
    with redirect_stdout(f):  # cattura l’output di summary()
        summary(model, input_size=(1, 224, 224))

print(f"✅ Summary salvato in: {SUMMARY_PATH}")


