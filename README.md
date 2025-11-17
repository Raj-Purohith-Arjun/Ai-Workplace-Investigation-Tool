# Grace: AI-Powered Workplace Investigation Tool

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python Version](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org)
[![Framework: FastAPI](https://img.shields.io/badge/Framework-FastAPI-green.svg)](https://fastapi.tiangolo.com/)
[![Framework: React](https://img.shields.io/badge/Framework-React-blue.svg)](https://reactjs.org/)


**Team Members:**
- Adarsh Kumar
- Dhruvraj Singh Rathore
- Prajnadipta Kundu
- Raj Arjun Purohith

**Professor:** Dr. Hadi Salman

**Project Timeline:** 14 Weeks (August 26, 2025 - December 12, 2025)


## Overview

**Grace** is an intelligent tool designed to assist HR professionals and managers by providing clear, AI-driven analysis of workplace scenarios. It leverages a custom fine-tuned Large Language Model (`SaulM-7B`) and a hierarchical Retrieval-Augmented Generation (RAG) pipeline to classify situations against a complex three-layer policy hierarchy: **Federal Law**, **State Law**, and **Company Policy**.

This tool was developed as a **Capstone Project at Texas A&M University**.


### Key Features (Planned)

* **Hierarchical RAG:** A novel retrieval system that respects policy priority. It searches for federal violations first, then state, then company, providing a legally defensible search path.
* **Custom Fine-Tuned LLM:** Uses **`SaulM-7B`**, a 7-billion parameter model fine-tuned on legal and HR data to specialize in workplace compliance reasoning.
* **Explainable AI (XAI):** Every classification (`Broken`, `Not Broken`, `Uncertain`) is returned in a clean JSON format with a detailed natural-language explanation and the *exact* `chunk_id` of the policies used.
* **Modern Tech Stack:** A responsive **React** frontend with a high-performance **FastAPI** backend.

* **Automated Email Notifications:** A system to automatically notify relevant parties (e.g., HR managers) upon the classification of a high-priority scenario.

### Project Architecture
![Fig1: GRACE Architecture](https://github.com/adarsh-k-tiwari/ai-workplace-investigation-tool/blob/main/backend/assets/HighLevelPipeline.png)

Grace operates on a decoupled architecture, optimized for scalability and maintainability.
*  **Frontend (React + Tailwind):** The user submits a scenario (e.g., "An employee was late...") to the React application.
*  **Backend (FastAPI):** The request is sent to the FastAPI backend.
*  **RAG Pipeline:** The backend embeds the query and performs a hierarchical search against a FAISS vector store containing Federal, State, and Company policies.
*  **Prompt Assemlby:** The backend creates a large, detailed prompt containing the user's query, the retrieval rules, and the raw text of the 5-10 retrieved policy chunks.
*  **LLM Inference:** This complete prompt is sent to the **`SaulM-7B`** model (hosted on HPRC/Azure), which analyzes the context and generates the final JSON classification.
*  **Response:** The final JSON is passed back to the frontend for display.

### Folder Structure

```
ai-workplace-investigation-tool/
├── backend/                            # Backend source code for model and fastapi endpoints
│   ├── assets/                         # Images and Data Visualizations
│   ├── azure/                          # Azure ML Studio setup to run Saulm-7b model
│   ├── data/
│   │   ├── raw/                        # Source PDF documents
│   │   └── processed/                  # Processed Data fed to RAG
│   │   └── synthetic/                  # Synthetic Scenarios
│   ├── database/                       # SQLite databse setup
│   ├── docs/                           # Documentation and presentations   
│   ├── logs/                           # Logging folder
│   ├── models/                         # Trained baseline and finetuned model
│   ├── notebooks/                      # Jupyter notebooks for each week
│   ├── resutls/                        # Results from RAG and LLM  
│   ├── src/    
│   │   ├── app/                        # Main app for Streamlit
│   │   ├── data_pipeline/              # Scripts for build faiss and synthetic scenarios
│   │   └── model_script/
│   │   │   └── baseline_classifier.py  # Baseline Classifier Logistic Regression
│   │   │   └── llm_classifier.py       # LLM Classifier (GPT/Grok/Saulm-7B/Gemini)
│   │   └── retrieval/
│   │   │   └── ranker.py               # Ranker for RAG
│   │   │   └── retrieval.py            # Retrieval for RAG
│   │   └── utils/
│   │   │   └── email_templates/        # Manager and HR notification email template
│   │   └── main.py                     # FastAPI main file
│   └── .env.example                    # environment variable example file for backend
│   └── requirements.txt                # backend module env setup file
├── frontend/                           # backend code containing model and fastapi endpoints
│   ├── public/                         # Holds static assets
│   ├── src/                            # Contains all the main application source code
│   │   ├── components/                 # Reusable, self-contained React components
│   │   ├── hooks/                      # Custom React hooks for shared logic
│   │   ├── lib/                        # Utility functions, API client setup
│   │   ├── pages/                      # Top-level components that represent a full page
│   │   ├── types/                      # Stores global TypeScript type definitions
│   │   ├── App.tsx                     # The root component of the React application
│   │   ├── main.tsx                    # main file that renders the React app into the DOM
│   ├── components.json                 # Configuration file
│   ├── .env.example                    # env file to store API endpoints for backend
└── LICENSE                             # License to use the software
└── README.md                           # This file
└── requirements.txt                    # Module Requirements file

```

## Setup and Installation

### Prerequisites
* Python 3.10+
* Node.js v18+ and `npm`
* Git

### Installation

1. **Clone the repository:**
```bash
git clone https://github.com/adarsh-k-tiwari/ai-workplace-investigation-tool.git
cd ai-workplace-investigation-tool
```

2. **Backend (FastAPI)**
```bash
# Navigate to the backend directory
cd backend

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate

# Install Python dependencies
pip install -r requirements.txt

# Create your .env file
cp .env.example .env
```


3. **Frontend (React + Tailwind)**
```bash
# Navigate to the frontend directory
cd frontend

# Install JavaScript dependencies
npm install
```

4. **Model Setup**
- Download the Model: Go to [HuggingFace Hub](https://huggingface.co/adarsh-k-tiwari/saulm-7b-grace) and download the `saulm-7b-Q4_K_M.gguf` file.
- Place the Model: Place the downloaded file in a known location on your inference server (`/backend/models/saul-7b-finetuned-quantized/saulm-7b-Q4_K_M.gguf`).
- Deploy the model on Azure ML Studio([Steps](https://github.com/adarsh-k-tiwari/ai-workplace-investigation-tool/blob/main/backend/azure/azure_setup.md))

### Running the Application
This application's inference is too heavy for a standard laptop. It's designed to run in one of two modes:
* **Option A: High-Performance (TAMU Faster HPRC/Azure)**

    This is the fastest, recommended method for using finetuned Saulm-7B model. The model runs on a powerful HPRC/Azure GPU, and inference takes ~10-15 seconds on on HPRC and 2-5 minutes on Azure.
    
    *Work In Progress: Need to add screenshot from TAMU FASTER HPRC cluster*


* **Option B: Using proprietary models (Gemini/GPT/Grok)**

    This is recommended when running low on hardware resources. It will take 5-10 seconds for inference
    1. Start backend server:
    ```bash
    cd backend
    uvicorn src.main:app --reload --port 5000
    ```

    2. Start frontend server:
    ```
    cd frontend
    npm run dev
    ```

## Component Details

**1. Data Preprocessing** ```(preprocess.py)```

Multi-file batch processing with page-by-page PDF text extraction, comprehensive error handling, and legal document structure preservation. Advanced text cleaning with NLTK tokenization, TF-IDF vectorization for legal vocabulary ranking, and domain-specific keyword extraction with contextual mapping. Context-aware paragraph chunking with page metadata preservation and structured multi-format data export (text, CSV, JSON) with timestamped logging for audit trails.

**2. Vector Database Builder** ```(build_faiss.py)```
Intelligent text segmentation using NLTK with configurable chunk size (512 tokens) and overlap (64 tokens), preserving statutory citations and legal entities. Pattern-based extraction for Texas statutes, case citations, and monetary amounts with automatic chunk type classification (statute, case_law, policy, enforcement). High-performance Sentence-BERT embeddings (384 dimensions) with FAISS index construction supporting multiple index types (Flat IP, IVF, HNSW) and comprehensive metadata management with persistent storage.

**3. Retrieval System** ```(retrieval.py)```
High-performance FAISS-based similarity search using normalized embeddings for cosine similarity with configurable top-k retrieval (default k=5). Real-time query embedding using pre-loaded Sentence-BERT model with automatic metadata enrichment including page numbers, similarity scores, and source file mapping. Lazy loading architecture with configuration-driven setup and memory-efficient index management for production deployment.

**4. Ranking Component** ```(ranker.py)```
Simple wrapper around FAISS retrieval providing clean API abstraction with configurable top-k parameter and consistent result formatting for LLM input. Comprehensive query logging with truncated previews, result count validation, and execution time tracking. Factory pattern initialization with create_ranker() convenience function for one-line setup and simplified import structure.

**5. LLM Classifier** ```(llm_classifier.py)```
Unified interface for OpenAI GPT-4o, Grok, and local Saul-7B-Base model with automatic selection based on environment variables, supporting GPU/CPU detection and FP16/FP32 dynamic precision. Structured prompt engineering for violation classification (Broken/Not Broken/Uncertain) with explicit JSON output format and context-aware instructions for top_k_results analysis. Robust response parsing with markdown code block handling, fallback manual parsing, and comprehensive JSON output management with model type tracking and audit trails.

**6. Baseline Classifier**```(baseline_classifier.py)```
Scikit-learn TF-IDF vectorization with max 500 features and n-gram range (1,3), combined with Logistic Regression classification using balanced class weights for multi-class violation detection. Optional synthetic noise injection (10% density) for baseline performance benchmarking and comprehensive evaluation metrics including accuracy, precision/recall/F1, and confusion matrix. Joblib serialization for model persistence with 80/20 stratified train-test split and end-to-end training pipeline.

**7. Scenario Generator** ```(scenario_generator.py)```
Automated LLM-based generation of workplace violation scenarios using GPT-4o or Grok API with structured JSON output including scenario text, alleged issue, ground truth label, evidence requirements, and legal citations with page numbers. Target-driven generation ensuring balanced label distribution (broken/not broken/uncertain) with configurable total count (default 1000) and legal domain prompt engineering for Texas employment law context. Batch processing with sequential API calls, error handling, unique ID generation, and UTF-8 JSON export with post-generation summary statistics.

**8. Logger Configuration** ```(logger_config.py)```
Dual-output logging system with simultaneous console and file logging using timestamped log files (app_YYYYMMDD_HHMMSS.log) and automatic logs/ directory creation. Unified log message format with timestamp, level, module name, and message, plus automatic handler cleanup to prevent duplicates. Module-level logger instance created on import providing zero-configuration logging for all downstream components with configurable verbosity levels.

**9. Main Application** ```(main.py)```
End-to-end RAG pipeline execution from semantic retrieval to LLM classification with single-query testing interface, top-k result visualization (default k=5), and similarity score display. Model-agnostic classification supporting environment-driven or explicit model type selection (auto/saul/gpt/grok) with structured JSON output to results/ directory. User-friendly console interface with clear section separators, progress messages, result summaries, and comprehensive logging of entire pipeline execution.


### Known Limitations

- Performance: The Saulm-7B model, even when quantized, is computationally massive. Running it on a CPU-only machine (like Azure free tier) is extremely slow, resulting in 2-5 minute response times.
- Static Knowledge Base: The RAG system's knowledge is limited to the documents processed into its FAISS vector store. It has no awareness of real-time legal or policy changes. If a new law is passed or a company policy is updated, the system will provide outdated and incorrect answers until the new data is manually processed and re-indexed.
- Data Ingestion Quality: The current data pipeline relies on text-based PDFs and brittle parsing rules.
    - No OCR: The system cannot process scanned documents or PDFs that are images, creating a major blind spot.
    - Brittle Parsing: The use of Regex for legal citation parsing can fail on complex or varied document layouts, potentially breaking the semantic context of retrieved chunks.


## License

This project is licensed under the MIT License. See the `LICENSE` file for details. All legal documents are used for educational purposes under fair use guidelines.

## Acknowledgments

- [Atlas Renewable Energy](https://www.atlasrenewableenergy.com/)
- [Occupational Safety and Health Administration](https://www.osha.gov/laws-regs/regulations/standardnumber/1910)
- [Texas Workforce Commission](https://www.twc.texas.gov/)
- [Institute of Data Science-Texas A&M University](https://tamids.tamu.edu/)