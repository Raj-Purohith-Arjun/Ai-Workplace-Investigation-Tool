from sqlalchemy.orm import Session
# --- ADD THIS IMPORT ---
from sqlalchemy import desc
from typing import Optional
# --- END ADD ---
from . import models, schemas
import uuid
from datetime import datetime

def create_case(db: Session, case: schemas.CaseCreate) -> models.Case:
    db_case = models.Case(
        id=str(uuid.uuid4()),
        manager_email=case.manager_email,
        original_scenario=case.original_scenario,
        llm_initial_verdict=case.llm_initial_verdict,
        llm_explanation=case.llm_explanation,
        citations=case.citations,
        status="Uncertain" if case.llm_initial_verdict == "Uncertain" else "Closed"
    )
    db.add(db_case)
    db.commit()
    db.refresh(db_case)
    return db_case

def get_cases(
    db: Session,
    manager_email: Optional[str] = None,
    status: Optional[str] = None,
    limit: Optional[int] = None,
) -> list[models.Case]:
    
    query = db.query(models.Case)

    if manager_email:
        query = query.filter(models.Case.manager_email == manager_email)

    if status:
        query = query.filter(models.Case.status == status)
    
    # Always sort by newest first
    query = query.order_by(desc(models.Case.submission_timestamp))

    if limit:
        query = query.limit(limit)
    
    return query.all()

def review_case(db: Session, case_id: str, review: schemas.CaseReview) -> models.Case:
    db_case = db.query(models.Case).filter(models.Case.id == case_id).first()
    if db_case:
        db_case.hr_final_verdict = review.hr_final_verdict
        db_case.hr_notes = review.hr_notes
        db_case.status = "Reviewed"
        db_case.review_timestamp = datetime.utcnow()
        db.commit()
        db.refresh(db_case)
    return db_case