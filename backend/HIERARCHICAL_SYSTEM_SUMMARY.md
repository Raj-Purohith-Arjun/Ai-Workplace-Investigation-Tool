# Hierarchical Policy Layer System - Implementation Summary

## Overview
Implemented a **three-layer hierarchical policy system** where violations are evaluated based on: **Federal > State > Company** precedence.

---

## 🎯 Key Changes Made

### 1. **FAISS Index** (`build_faiss.py`)
- Added `policy_layer` metadata to every chunk
- Automatic layer detection based on source file names:
  - **Federal**: FairLaborStandAct
  - **State**: Texas_LE_Easy_Guide, texas-guidebook-for-employers-2024
  - **Company**: Atlas-Renewable-Energy-Code-of-Conduct

### 2. **Retrieval** (`retrieval.py`)
- New `search_hierarchical()` method
- Gets **top-K results from EACH layer** separately
- Returns: `{federal: [...], state: [...], company: [...]}`

### 3. **Ranker** (`ranker.py`)
- New `get_top_k_hierarchical()` method
- Wraps hierarchical retrieval with business logic
- Adds summary statistics

### 4. **LLM Classifier** (`llm_classifier.py`)
- Updated prompt to **only** use hierarchical results
- Instructs LLM to follow hierarchy: Federal > State > Company
- Requires LLM to mention which layer(s) informed decision
- Natural language: "Federal sources don't address this, but state and company policies..."

### 5. **Streamlit App** (`app.py`)
- Displays citations **grouped by policy layer** (🔴 Federal, 🔵 State, 🟢 Company)
- Shows which layer(s) contain relevant policies
- Clear visual hierarchy

---

## 📊 Test Results

### Query: "An employee brings a small pocket knife into the workplace"

**Retrieved Results:**
- **Federal**: 5 results (lower relevance - workplace safety provisions)
- **State**: 5 results (higher relevance - employer liability for weapons)
- **Company**: 5 results (**highest relevance** - "NO weapons are to be brought into the workplace")

**Expected LLM Decision:**
- Company policy directly prohibits weapons → **"Broken"**
- LLM should cite the company policy as primary evidence

---

## 🗂️ Saved Files

1. **`results/hierarchical_retrieval_results.json`** (16KB)
   - Full hierarchical retrieval results
   - All chunks with policy_layer metadata

2. **`results/hierarchical_retrieval_summary.txt`** (4KB)
   - Human-readable summary
   - Easy to inspect results per layer

---

## 🔧 How to Run

### Test Full Pipeline
```bash
source venv/bin/activate
python -m src.main
```

### Run Streamlit App
```bash
streamlit run src/app/app.py
```

### Rebuild FAISS Index (if needed)
```bash
python -m src.data_pipeline.build_faiss
```
