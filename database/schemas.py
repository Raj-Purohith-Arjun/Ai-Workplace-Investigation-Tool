from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime

# --- Base Schema ---
class CaseBase(BaseModel):
    original_scenario: str
    llm_initial_verdict: str
    llm_explanation: str
    citations: List[str]

# --- Schema for Creating a Case ---
class CaseCreate(CaseBase):
    manager_email: str

# --- Schema for HR Review---
class CaseReview(BaseModel):
    hr_final_verdict: str
    hr_notes: str

# --- Schema for Sending Data Back to React ---
class Case(CaseBase):
    id: str
    manager_email: str
    status: str
    submission_timestamp: datetime
    
    hr_final_verdict: Optional[str] = None
    hr_notes: Optional[str] = None
    review_timestamp: Optional[datetime] = None

    class Config:
        orm_mode = True