import os
import joblib
from app.config import MODEL_PATH
from app.ml.feature_extraction import extract_hog_features

def predict_smile(image_bytes: bytes) -> str:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model file not found. Please train the model first.")
    
    clf = joblib.load(MODEL_PATH)
    features = extract_hog_features(image_bytes)
    prediction = clf.predict([features])[0]
    return prediction