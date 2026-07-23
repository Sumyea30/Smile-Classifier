from fastapi import APIRouter, Request, Depends
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session
from app.database import get_db
from app.models import History

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")

@router.get("/history")
def history_page(request: Request, db: Session = Depends(get_db)):
    records = db.query(History).order_by(History.created_at.desc()).all()
    return templates.TemplateResponse(
        request=request,
        name="history.html",
        context={
            "records": records
        }
    )