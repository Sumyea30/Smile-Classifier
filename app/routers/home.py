from fastapi import APIRouter, Request, Depends
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session
from app.database import get_db
from app.models import ModelMetadata

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")

@router.get("/")
def home(request: Request, db: Session = Depends(get_db)):
    meta = db.query(ModelMetadata).first()
    last_trained = meta.last_trained_at.strftime("%Y-%m-%d %H:%M:%S UTC") if meta else "Never Trained"
    return templates.TemplateResponse(
    request=request, 
    name="home.html", 
    context={"some_var": "value"}  # include any additional variables here if you have them
)