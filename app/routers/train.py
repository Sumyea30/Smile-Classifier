import os
import shutil
from typing import List
from fastapi import APIRouter, Request, UploadFile, File, Depends
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.database import get_db
from app.config import TEMP_TRAIN_DIR, MODEL_PATH
from app.ml.train import retrain_model

import os

TEMP_TRAIN_DIR = os.path.join("data", "train")

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")

@router.get("/train")
def train_page(request: Request):
    return templates.TemplateResponse(request=request, name="train.html")

@router.post("/train")
async def train_model_endpoint(
    request: Request,
    smiling_files: List[UploadFile] = File(...),
    not_smiling_files: List[UploadFile] = File(...),
    db: Session = Depends(get_db)
):
    # Filter empty file inputs
    valid_smiling = [f for f in smiling_files if f.filename and f.filename.strip()]
    valid_not_smiling = [f for f in not_smiling_files if f.filename and f.filename.strip()]

    if not valid_smiling or not valid_not_smiling:
        return templates.TemplateResponse(
            request=request,
            name="train.html",
            context={"message": "Please upload at least one image for both categories."}
        )

    try:
        # Clear existing temporary training data to prevent mixing datasets
        if os.path.exists(TEMP_TRAIN_DIR):
            shutil.rmtree(TEMP_TRAIN_DIR)
        os.makedirs(TEMP_TRAIN_DIR, exist_ok=True)

        # Save uploaded files
        for label, files in [("smiling", valid_smiling), ("not_smiling", valid_not_smiling)]:
            target_dir = os.path.join(TEMP_TRAIN_DIR, label)
            os.makedirs(target_dir, exist_ok=True)
            for file in files:
                file_path = os.path.join(target_dir, file.filename)
                with open(file_path, "wb") as buffer:
                    shutil.copyfileobj(file.file, buffer)

        # Train new model (will delete/overwrite previous model)
        retrain_model(db)

        message = "Old model cleared! New model trained successfully."
    except Exception as e:
        message = f"Training failed: {str(e)}"

    return templates.TemplateResponse(
        request=request,
        name="train.html",
        context={"message": message}
    )