from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Start with 2 labels to keep things tight; expand later.
LABELS = ["Pneumonia", "Cardiomegaly", "Effusion"]

IMG_SIZE = 224
BATCH_SIZE = 32
LR = 1e-4
EPOCHS = 5
SEED = 42
