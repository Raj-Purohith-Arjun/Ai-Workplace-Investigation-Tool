import os
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import resend
from typing import List, Optional

# Import our new database modules
from sqlalchemy.orm import Session
from database import crud, models, schemas
from database.session import SessionLocal, engine

# Create all database tables on startup
models.Base.metadata.create_all(bind=engine)

load_dotenv()
app = FastAPI()

# CORS Middleware
origins = ["http://localhost:8080"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

resend.api_key = os.getenv("RESEND_API_KEY")

# Dependency to get DB session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@app.post("/api/cases", response_model=schemas.Case)
async def create_new_case(case: schemas.CaseCreate, db: Session = Depends(get_db)):
    """
    Create a new case and send email if status is Uncertain."""
    db_case = crud.create_case(db, case)
    
    if db_case.status == "Uncertain":
        try:
            params = {
                "from": "GRACE System <onboarding@resend.dev>",
                "to": "adarshkumar352@gmail.com",
                "subject": f"New Uncertain Case for Review: #{db_case.id[:6]}",
                "html": (
                    f"<p>A new case (ID: {db_case.id[:6]}) submitted by John Doe is pending for your review. Please review the details below and log in to the GRACE system to take the necessary action.</p>"
                    f"<p><strong>Original Scenario:</strong> {db_case.original_scenario}</p>"
                    f"<p>Initial Verdict: <strong>{db_case.llm_initial_verdict}</strong></p>"
                    f"<p>Explanation: {db_case.llm_explanation}</p>"
                    f"<p>Citations: {', '.join(db_case.citations)}</p>"
                    f"<p>Please log in to the GRACE application to assess this case.</p>"
                    f"<p>Thank you!</p>"
                    f"<p>-- GRACE System</p>"
                    f"********** Note: This is an automated email, please do not reply. **********"
                ),
            }
            email = resend.Emails.send(params)
            print(f"Email sent to HR, ID: {email['id']}")
        except Exception as e:
            print(f"Error sending HR email: {e}")
    
    return db_case


@app.put("/api/cases/{case_id}/review", response_model=schemas.Case)
async def review_existing_case(case_id: str, review: schemas.CaseReview, db: Session = Depends(get_db)):
    """
    Review an existing case and send email notification to manager.
    """
    db_case = crud.review_case(db, case_id=case_id, review=review)
    if not db_case:
        raise HTTPException(status_code=404, detail="Case not found")

    try:
        params = {
            "from": "GRACE System <onboarding@resend.dev>",
            "to": "adarshkumar352@gmail.com",
            "subject": f"Case Resolved: #{db_case.id[:6]}",
            "html": (
                f"<strong>Case Review Complete</strong>"
                f"<p>Your case (ID: {db_case.id[:6]}) has been reviewed.</p>"
                f"<p>Final Verdict: <strong>{db_case.hr_final_verdict}</strong></p>"
                f"<p>HR Notes: <em>{db_case.hr_notes}</em></p>"
                f"<p>Thank you for using the GRACE system!</p>"
                f"<p>-- GRACE System</p>"
                f"********** Note: This is an automated email, please do not reply. **********"
            ),
        }
        email = resend.Emails.send(params)
        print(f"Email sent to manager, ID: {email['id']}")
    except Exception as e:
        print(f"Error sending manager email: {e}")

    return db_case

# --- ADD THIS NEW, FLEXIBLE ENDPOINT ---
@app.get("/api/cases", response_model=List[schemas.Case])
def read_cases(
    manager_email: Optional[str] = None,
    status: Optional[str] = None,
    limit: Optional[int] = None,
    db: Session = Depends(get_db)
):
    cases = crud.get_cases(
        db,
        manager_email=manager_email,
        status=status,
        limit=limit
    )
    return cases