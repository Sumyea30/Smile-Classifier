import os
import uuid
from fastapi import APIRouter, Request, UploadFile, File, Depends
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.database import get_db
from app.config import UPLOAD_DIR
from app.ml.inference import predict_smile
from app.models import History

# Define router before using decorator `@router`
router = APIRouter()
templates = Jinja2Templates(directory="app/templates")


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
        # 1. Read bytes ONCE from stream
        contents = await file.read()
        
        # 2. Run model prediction
        label = predict_smile(contents)

        # 3. Save uploaded file with a unique filename
        filename = f"{uuid.uuid4().hex}.jpg"
        file_path = os.path.join(UPLOAD_DIR, filename)
        
        with open(file_path, "wb") as f:
            f.write(contents)

        # 4. Create browser-accessible static relative path
        rel_path = f"/static/uploads/{filename}"

        # 5. Store history entry in DB (each statement on its own line)
        db_entry = History(
            image_path=rel_path,
            resultant_class=label
        )
        db.add(db_entry)
        db.commit()

        # 6. Render template with result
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
            context={
                "error": f"Error: {str(e)}"
            }
        )