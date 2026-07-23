import os
import joblib
import glob
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier

from app.config import MODEL_PATH, TEMP_TRAIN_DIR, DATABASE_URL  # <-- Using central config path
from app.ml.models import ModelMetadata
from app.ml.feature_extraction import extract_hog_features

def retrain_model(db):
    # 1. Delete previous model file if present
    if os.path.exists(MODEL_PATH):
        os.remove(MODEL_PATH)

    X, y = [], []

    # 2. Find images in TEMP_TRAIN_DIR
    for label in ["smiling", "not_smiling"]:
        folder_path = os.path.join(TEMP_TRAIN_DIR, label)
        # Search for common image formats
        img_paths = glob.glob(os.path.join(folder_path, "*.[jJ][pP][gG]")) + \
                    glob.glob(os.path.join(folder_path, "*.[jJ][pP][eE][gG]")) + \
                    glob.glob(os.path.join(folder_path, "*.[pP][nN][gG]"))
        
        for img_path in img_paths:
            features = extract_hog_features(img_path)
            if features is not None:
                X.append(features)
                y.append(label)

    if not X:
        raise ValueError("No valid images found for training.")

    # 3. Train model
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X, y)

    # 4. Save model file
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(clf, MODEL_PATH)