import os
import sys
import json
import shutil
import tempfile
from functools import lru_cache
from typing import List, Optional, Any

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from sqlalchemy.orm import Session
from dotenv import load_dotenv
import resend

# -----------------------------
# Project Imports
# -----------------------------
from database import crud, models, schemas
from database.session import SessionLocal, engine

# Allow absolute imports for `src/*`
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Jinja templates folder
templates = Jinja2Templates(directory="src/utils/email_templates")

# -----------------------------
# Cached Model Loaders
# -----------------------------
@lru_cache
def get_ranker():
    try:
        from src.retrieval.ranker import create_ranker
        return create_ranker()
    except Exception as e:
        print(f"ERROR loading ranker: {e}")
        return None

@lru_cache
def get_llm_classifier():
    try:
        from src.model_script.llm_classifier import llm_predict_from_object
        return llm_predict_from_object
    except Exception as e:
        print(f"ERROR loading classifier: {e}")
        return None

# -----------------------------
# Request Models
# -----------------------------
class AnalyzeRequest(BaseModel):
    query: str
    top_k: int = 5


# -----------------------------
# FastAPI Setup
# -----------------------------
models.Base.metadata.create_all(bind=engine)
load_dotenv()

app = FastAPI()

origins = [
    "http://localhost:8080", "http://127.0.0.1:8080",
    "http://localhost:5173", "http://127.0.0.1:5173",
    "http://localhost:3000", "http://127.0.0.1:3000",
    "http://192.168.1.156:8080",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

resend.api_key = os.getenv("RESEND_API_KEY")

# -----------------------------
# DB Dependency
# -----------------------------
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# -----------------------------
# Replace Chunk IDs in Explanation
# -----------------------------
def _replace_chunk_ids(final_json: dict) -> dict:
    try:
        citations = final_json.get("filtered_citations", {})
        all_citations = (
            citations.get("federal", []) +
            citations.get("state", []) +
            citations.get("company", [])
        )

        replacement_map = {
            c.get("chunk_id"): f"{c.get('source_file', 'Unknown')} (Page: {c.get('page_number', 'N/A')})"
            for c in all_citations if c.get("chunk_id")
        }

        explanation = final_json.get("Explanation", "")
        for chunk_id, replacement in replacement_map.items():
            explanation = explanation.replace(f"({chunk_id})", f"({replacement})")
            explanation = explanation.replace(chunk_id, replacement)

        final_json["Explanation"] = explanation
    except Exception as e:
        print(f"WARNING: Failed to replace chunk IDs: {e}")

    return final_json


# ===============================================================
#                     API ROUTES
# ===============================================================

# -----------------------------
# RAG + LLM ANALYZE ENDPOINT
# -----------------------------
@app.post("/api/analyze")
async def analyze_scenario(request: AnalyzeRequest) -> Any:
    ranker = get_ranker()
    llm_predict = get_llm_classifier()

    if not ranker or not llm_predict:
        raise HTTPException(status_code=500, detail="Core models failed to load.")

    temp_dir = tempfile.mkdtemp()

    try:
        # Retrieval
        hierarchical_results = ranker.get_top_k_hierarchical(
            request.query,
            top_k_per_layer=request.top_k
        )
        output_data = {"query": request.query, "hierarchical_results": hierarchical_results}

        retrieval_file = os.path.join(temp_dir, "retrieval_results.json")
        with open(retrieval_file, "w") as f:
            json.dump(output_data, f, indent=2)

        # LLM classification
        llm_predict(output_data, temp_dir)

        final_json_file = os.path.join(temp_dir, "retrieval_results_llm.json")
        if not os.path.exists(final_json_file):
            raise HTTPException(status_code=500, detail="LLM failed to produce output.")

        final_json = json.load(open(final_json_file))

        return _replace_chunk_ids(final_json)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        shutil.rmtree(temp_dir)


# -----------------------------
# Create New Case
# -----------------------------
@app.post("/api/cases", response_model=schemas.Case)
async def create_new_case(case: schemas.CaseCreate, db: Session = Depends(get_db)):
    db_case = crud.create_case(db, case)

    # Render HTML email using template
    html_content = templates.TemplateResponse(
        "hr_notification.html",
        {
            "request": None,
            "case_id": db_case.id[:6],
            "manager_name": "John Deo",
            "manager_email": db_case.manager_email,
            "original_scenario": db_case.original_scenario,
            "llm_initial_verdict": db_case.llm_initial_verdict,
            "llm_explanation": db_case.llm_explanation,
        }
    ).body.decode("utf-8")

    if db_case.status == "Uncertain":
        try:
            resend.Emails.send({
                "from": "GRACE System <grace@resend.dev>",
                "to": "adarshkumar352@gmail.com",
                "subject": f"New Uncertain Case for Review: #{db_case.id[:6]}",
                "html": html_content,
            })
        except Exception as e:
            print(f"Email error: {e}")

    return db_case


# -----------------------------
# Review Case (HR → Manager Email)
# -----------------------------
@app.put("/api/cases/{case_id}/review", response_model=schemas.Case)
async def review_existing_case(case_id: str, review: schemas.CaseReview, db: Session = Depends(get_db)):
    db_case = crud.review_case(db, case_id, review)
    if not db_case:
        raise HTTPException(status_code=404, detail="Case not found")

    # --- START OF FIX ---
    # Use the CORRECT variable names from your schema
    
    html_content = templates.TemplateResponse(
        "manager_notification.html",
        {
            "request": None,
            "case_id": db_case.id[:6],
            "hr_manager_name": "Jane Roe",
            "hr_manager_email": "jane.roe@company.com",
            "original_scenario": db_case.original_scenario,
            "llm_initial_verdict": db_case.llm_initial_verdict,
            
            # These are the 3 corrected lines:
            "hr_final_decision": db_case.hr_final_verdict,
            "hr_comments": db_case.hr_notes,
            "decision_date": db_case.review_timestamp.isoformat() if db_case.review_timestamp else "N/A"
        }
    ).body.decode("utf-8")
    
    # --- END OF FIX ---

    try:
        resend.Emails.send({
            "from": "GRACE System <grace@resend.dev>",
            "to": "adarshkumar352@gmail.com",
            "subject": f"Case Resolved: #{db_case.id[:6]}",
            "html": html_content,
        })
    except Exception as e:
        print(f"Email error: {e}")
    return db_case


# -----------------------------
# Read Cases
# -----------------------------
@app.get("/api/cases", response_model=List[schemas.Case])
def read_cases(
    manager_email: Optional[str] = None,
    status: Optional[str] = None,
    limit: Optional[int] = None,
    db: Session = Depends(get_db)
):
    return crud.get_cases(
        db,
        manager_email=manager_email,
        status=status,
        limit=limit
    )
