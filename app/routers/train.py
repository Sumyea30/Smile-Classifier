import os
import shutil
from typing import List
from fastapi import APIRouter, Request, UploadFile, File, Depends
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.database import get_db
from app.config import TEMP_TRAIN_DIR
from app.ml.train import retrain_model

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")

MAX_FILES_COUNT = 100         # Max 100 files per category
MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # Max 5 MB per file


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
    # Filter out empty input selections
    valid_smiling = [f for f in smiling_files if f.filename and f.filename.strip()]
    valid_not_smiling = [f for f in not_smiling_files if f.filename and f.filename.strip()]

    # 1. Require at least one image per category
    if not valid_smiling or not valid_not_smiling:
        return templates.TemplateResponse(
            request=request,
            name="train.html",
            context={"message": "Please upload at least one image for both categories."}
        )

    # 2. Validate File Count Limits
    # Instead of raising HTTPException(status_code=400, detail="..."):
    if len(valid_smiling) > MAX_FILES_COUNT or len(valid_not_smiling) > MAX_FILES_COUNT:
        return templates.TemplateResponse(
        request=request,
        name="train.html",
        context={"message": f"Too many files! Maximum limit is {MAX_FILES_COUNT} images per category."}
    )

    # 3. Validate Individual File Sizes
    all_uploads = valid_smiling + valid_not_smiling
    for file in all_uploads:
        contents = await file.read()
        if len(contents) > MAX_FILE_SIZE_BYTES:
            return templates.TemplateResponse(
                request=request,
                name="train.html",
                context={"message": f"File '{file.filename}' exceeds the 5 MB limit."}
            )
        # Reset file buffer cursor back to start so shutil can copy it later
        await file.seek(0)

    try:
        # Clear previous temporary training data
        if os.path.exists(TEMP_TRAIN_DIR):
            shutil.rmtree(TEMP_TRAIN_DIR)
        os.makedirs(TEMP_TRAIN_DIR, exist_ok=True)

        # Save validated files to temporary directory
        for label, files in [("smiling", valid_smiling), ("not_smiling", valid_not_smiling)]:
            target_dir = os.path.join(TEMP_TRAIN_DIR, label)
            os.makedirs(target_dir, exist_ok=True)
            for file in files:
                file_path = os.path.join(target_dir, file.filename)
                with open(file_path, "wb") as buffer:
                    shutil.copyfileobj(file.file, buffer)

        # Trigger ML retraining pipeline
        retrain_model(db)

        message = "Old model cleared! New model trained successfully."
    except Exception as e:
        message = f"Training failed: {str(e)}"

    return templates.TemplateResponse(
        request=request,
        name="train.html",
        context={"message": message}
    )