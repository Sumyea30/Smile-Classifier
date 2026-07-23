from sqlalchemy import Column, Integer, String, DateTime
from datetime import datetime
from app.database import Base

class History(Base):
    __tablename__ = "history"
    __table_args__ = {'extend_existing': True}  

    id = Column(Integer, primary_key=True, index=True)
    image_path = Column(String, nullable=False)
    resultant_class = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

class ModelMetadata(Base):
    __tablename__ = "model_metadata"
    __table_args__ = {'extend_existing': True}  

    id = Column(Integer, primary_key=True, index=True)
    model_type = Column(String, default="RandomForestClassifier")
    last_trained_at = Column(DateTime, default=datetime.utcnow)