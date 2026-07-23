import os

# 1. Base Directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 2. Directory for Classify Image Uploads
UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)  # Automatically creates static/uploads if missing

# 3. Directory for Storing Uploaded Training Datasets
TEMP_TRAIN_DIR = os.path.join(BASE_DIR, "data", "train")

# 4. Directory for Saving Trained ML Models
SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
os.makedirs(SAVED_MODELS_DIR, exist_ok=True)

# 5. Path for Trained Model File (.pkl)
MODEL_PATH = os.path.join(SAVED_MODELS_DIR, "smile_classifier.pkl")

# 6. Database Configuration (SQLite)
DATABASE_URL = f"sqlite:///{os.path.join(BASE_DIR, 'app.db')}"