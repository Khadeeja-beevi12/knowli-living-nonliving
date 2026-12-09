from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_CSV = ROOT / "data" / "living_nonliving_dataset.csv"
HERO_IMAGE = ROOT / "assets" / "heroes.jpeg"        # picture with Knowli Hero & Knowli Shero
EXAMPLE_IMG_DIR = ROOT / "assets" / "examples"      # optional real photos (elephant.jpg ...)
MODEL_PATH = ROOT / "models" / "knowli_model.joblib"
REPORT_DIR = ROOT / "reports"

FEATURES = ["grows", "needs_food", "needs_water", "breathes"]
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Below this confidence (for words NOT in the dataset) the app says "I am not sure".
CONFIDENCE_THRESHOLD = 0.65
