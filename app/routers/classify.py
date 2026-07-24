import os
import uuid
from fastapi import APIRouter, Request, UploadFile, File, Depends
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.database import get_db
from app.config import UPLOAD_DIR
from app.ml.inference import predict_smile
from app.models import History

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")

MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB


@router.get("/classify")
def classify_page(request: Request):
    return templates.TemplateResponse(request=request, name="classify.html")


@router.post("/classify")
async def classify_image(
    request: Request,
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    try:
        # 1. Read bytes ONCE
        contents = await file.read()

        # 2. Check File Size Limit (5 MB)
        if len(contents) > MAX_FILE_SIZE_BYTES:
            return templates.TemplateResponse(
                request=request,
                name="classify.html",
                context={"error": "File size exceeds the 5 MB limit. Please upload a smaller image."}
            )

        # 3. Run model prediction
        label = predict_smile(contents)

        # 4. Save uploaded file with a unique filename
        filename = f"{uuid.uuid4().hex}.jpg"
        file_path = os.path.join(UPLOAD_DIR, filename)

        with open(file_path, "wb") as f:
            f.write(contents)

        # 5. Create browser-accessible static path
        rel_path = f"/static/uploads/{filename}"

        # 6. Store history record in DB
        db_entry = History(
            image_path=rel_path,
            resultant_class=label
        )
        db.add(db_entry)
        db.commit()

        # 7. Render result
        return templates.TemplateResponse(
            request=request,
            name="result.html",
            context={
                "image_path": rel_path,
                "resultant_class": label
            }
        )
    except Exception as e:
        return templates.TemplateResponse(
            request=request,
            name="classify.html",
            context={"error": f"Error: {str(e)}"}
        )