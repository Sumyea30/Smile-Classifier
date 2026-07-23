from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
import os

from app.database import Base, engine
from app.routers import home, train, classify, history

app = FastAPI()

# 1. Mount the static directory so browser can load images from /static/...
app.mount("/static", StaticFiles(directory="static"), name="static")

# Database startup
try:
    Base.metadata.create_all(bind=engine)
except Exception as e:
    print(f"Database setup note: {e}")

# Include routers
app.include_router(home.router)
app.include_router(train.router)
app.include_router(classify.router)
app.include_router(history.router)