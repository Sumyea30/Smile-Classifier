# ✨ Smile Classifier Web Application

A full-stack machine learning web application built with **FastAPI**, **Scikit-Learn**, **OpenCV/scikit-image**, and **Bootstrap 5**. The application classifies facial expressions into **`smiling`** or **`not_smiling`** using Histogram of Oriented Gradients (HOG) feature extraction and a Random Forest Classifier.

---

## 🎨 Features
* **Modern Pink UI:** Custom pink-themed user interface with interactive cards and responsive design.
* **Image Classification:** Upload any photo to predict whether the face is smiling or not in real-time.
* **On-the-Fly Retraining:** Re-train the machine learning model directly via the web UI by uploading custom image sets.
* **Classification History:** Log past predictions with image thumbnails, predicted classes, and timestamps stored in a SQLite database via SQLAlchemy.
* **Robust ML Pipeline:** Uses grayscale conversion, image normalization, HOG feature extraction, and Random Forest classification.

---

## ⚙️ Machine Learning Pipeline Overview
1. **Upload:** Image raw bytes are read from the web UI upload endpoint.
2. **Preprocessing:** Converted to 1-channel grayscale and resized to $64 \times 64$ pixels to reduce color noise and dimensionality.
3. **Feature Extraction (HOG):** Uses `skimage.feature.hog` to compute spatial edge and gradient orientations around mouth and eye contours.
4. **Inference & Storage:** `RandomForestClassifier` evaluates feature vectors, returns the predicted label, and logs the result to SQLite (`app.db`).

---

## 🛠️ Tech Stack
* **Backend Framework:** FastAPI (Python)
* **Server:** Uvicorn
* **Machine Learning & CV:** Scikit-Learn, Scikit-Image, OpenCV (`cv2`), NumPy
* **Database & ORM:** SQLite, SQLAlchemy
* **Frontend:** Jinja2 Templates, HTML5, CSS3, Bootstrap 5

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone [https://github.com/Sumyea30/Smile-Classifier](https://github.com/Sumyea30/Smile-Classifier)
cd Smile-Classifier