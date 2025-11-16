from pydantic import BaseModel, ConfigDict
from typing import List, Optional, Any, Union  # <-- Import Union
from datetime import datetime

# --- 1. Define the Pydantic model for a Citation ---
class Citation(BaseModel):
    category: str
    content: str
    source_file: str
    
    # --- THIS IS THE FIX ---
    # Allow page_number to be an int or a str, or None
    page_number: Optional[Union[str, int]] = None 
    
    # Use modern Pydantic V2 config to:
    # 1. Allow extra fields ("extra": "allow")
    # 2. Read from database models ("from_attributes": True)
    model_config = ConfigDict(extra="allow", from_attributes=True)


# --- 2. CaseBase now uses List[Citation] ---
class CaseBase(BaseModel):
    original_scenario: str
    llm_initial_verdict: str
    llm_explanation: str
    citations: List[Citation] # This is correct


# --- 3. Model for CREATING a case (from React) ---
class CaseCreate(CaseBase):
    manager_email: str


# --- 4. Model for REVIEWING a case (from HR Dashboard) ---
class CaseReview(BaseModel):
    hr_final_verdict: str
    hr_notes: str


# --- 5. Model for RESPONDING with case data (to React) ---
class Case(CaseBase):
    id: str
    manager_email: str
    status: str
    submission_timestamp: datetime
    
    hr_final_verdict: Optional[str] = None
    hr_notes: Optional[str] = None
    review_timestamp: Optional[datetime] = None

    # Use modern Pydantic V2 config
    model_config = ConfigDict(from_attributes=True)