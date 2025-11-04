import uuid
from sqlalchemy import Column, String, DateTime, func, JSON
from sqlalchemy.dialects.postgresql import UUID
from .session import Base  

class Case(Base):
    __tablename__ = "cases"

    # Core Case Info
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    manager_email = Column(String, nullable=False)
    original_scenario = Column(String, nullable=False)
    status = Column(String, default="Uncertain") 
    
    # AI Analysis Info
    llm_initial_verdict = Column(String)
    llm_explanation = Column(String)
    citations = Column(JSON, default=[]) 

    # HR Review Info
    hr_final_verdict = Column(String, nullable=True)
    hr_notes = Column(String, nullable=True)
    
    # Timestamps
    submission_timestamp = Column(DateTime(timezone=True), server_default=func.now())
    review_timestamp = Column(DateTime(timezone=True), nullable=True)