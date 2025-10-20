from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# === Model Text ===
text = """DenseNet121 – Custom (input: 1×224×224, output: 3 classes)
---------------------------------------------------------
1️⃣ Conv2d(1→64, kernel=7, stride=2) + BatchNorm + ReLU
2️⃣ MaxPool(3×3)
3️⃣ DenseBlock(6 layers) → Transition(AvgPool)
4️⃣ DenseBlock(12 layers) → Transition(AvgPool)
5️⃣ DenseBlock(24 layers) → Transition(AvgPool)
6️⃣ DenseBlock(16 layers)
7️⃣ AdaptiveAvgPool(1×1)
8️⃣ Linear(1024 → 3)
---------------------------------------------------------
Total parameters: ~6.95M"""

# === Paths ===
base_dir = Path(__file__).resolve().parent
txt_path = base_dir / "Results" / "densenet121_summary_short.txt"

# === 1️⃣ Save as .txt ===
txt_path.write_text(text, encoding="utf-8")

# === 2️⃣ Create image from text ===
font = ImageFont.truetype("consola.ttf", 16) if Path("C:/Windows/Fonts/consola.ttf").exists() else ImageFont.load_default()
lines = text.split("\n")
max_width = max(font.getlength(line) for line in lines)
img_height = 30 + len(lines) * 22
img = Image.new("RGB", (int(max_width) + 60, img_height), color=(30, 30, 30))
draw = ImageDraw.Draw(img)
y = 20
for line in lines:
    draw.text((30, y), line, font=font, fill=(220, 220, 220))
    y += 22

print(f"✅ Saved:\n- {txt_path}")
