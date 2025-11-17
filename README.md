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

## Running the Application
This application's inference is too heavy for a standard laptop. It's designed to run in one of two modes:
* **Option A: High-Performance (HuggingFace Hub/Azure)**

    This is the fastest, recommended method for using finetuned Saulm-7B model. The model runs on a powerful HuggingFace(Nvidia T4-16 GB:1xGPU)/Azure(CPU Only), and inference takes ~10-15 seconds on on HuggingeFace and 2-5 minutes on Azure.
    
    ![Fig2: HuggingFace Inference Endpoint](https://github.com/adarsh-k-tiwari/ai-workplace-investigation-tool/blob/main/backend/assets/huggingface-endpoint.png)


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

![Demo Video](https://github.com/adarsh-k-tiwari/ai-workplace-investigation-tool/blob/main/backend/assets/DemoVideo.gif)

## Component Details

**1. Data Preprocessing**```(preprocess.py)```
* Batch-processes multiple PDF documents, extracting raw text while preserving legal document structure.
* Cleans and tokenizes text using NLTK and ranks legal vocabulary using TF-IDF.
* Chunks text into context-aware paragraphs, preserving all metadata (like page numbers).
* Exports processed data to multiple formats (JSON, CSV) with detailed audit logs.

**2. Vector Database Builder**```(build_faiss.py)```
* Segments text into 512-token chunks with a 64-token overlap using NLTK.
* Uses pattern-matching (regex) to identify and classify chunks (e.g., statute, case_law, policy).
* Generates high-performance, 384-dimension Sentence-BERT embeddings for all chunks.
* Builds and persists a FAISS index (supporting Flat IP, IVF, HNSW) for efficient searching.

**3. Retrieval System**```(retrieval.py)```
* Performs high-speed FAISS similarity search (cosine similarity) with a configurable top_k value.
* Implements the core Hierarchical RAG logic, searching Federal, State, and Company layers in order of priority.
* Enriches retrieval results in real-time with metadata (page numbers, source files, similarity scores).

**4. Ranking Component**```(ranker.py)```
* Provides a simple wrapper and clean API abstraction (create_ranker()) over the complex retrieval system.
* Formats retrieval results into a consistent JSON structure, ready for the LLM classifier.
* Includes comprehensive logging for query text, result counts, and execution time.

**5. LLM Classifier**```(llm_classifier.py)```
* Provides a unified interface to switch between multiple LLM backends (OpenAI, Gemini, and the custom Hugging Face endpoint).
* Automatically selects the LLM to use based on available environment variables.
* Constructs the complex, large-scale SYSTEM_PROMPT by combining rules with the RAG context.
* Includes robust logic to parse the model's (often imperfect) text output, find chunk_... IDs, and format the final JSON.

**6. Baseline Classifier**```(baseline_classifier.py)```
* A non-LLM baseline model using scikit-learn (TF-IDF + Logistic Regression).
* Used for benchmarking to prove the value of the advanced RAG + LLM approach.
* Includes a full pipeline for training, 80/20 stratified split, and evaluation (Accuracy, F1, etc.).

**7. Scenario Generator**```(scenario_generator.py)```
* Uses a powerful external LLM (like Grok-4) to generate synthetic training and test data.
* Generates a balanced dataset of scenarios (`Broken`, `Not Broken`, `Uncertain`).
* Outputs structured JSON containing the scenario, ground truth label, and legal citations.

**8. Main Application**```(main.py)```
* Provides a high-performance FastAPI web server to act as the application's backend.
* Exposes REST API endpoints (e.g., `/api/analyze`) to connect the React frontend to the RAG pipeline.
* Handles all database logic (via `SQLAlchemy`) for creating, reading, and updating investigation "cases".
* Integrates the Resend API to send automated email notifications to managers and HR.

**9. Frontend Application**```(frontend/)```
* A modern React frontend built with Vite and TypeScript for a fast, type-safe user experience.
* Uses `shadcn/ui` and Tailwind CSS for the component library and styling.
* Handles all user interactions, API requests to the FastAPI backend, and renders the final classification.
* Includes a full-featured `Case Management` dashboard for HR users to review and resolve `Uncertain` cases.

**10. Model Deployment**```(azure/ & huggingface/)```
* Quantization: The SaulM-7B model was quantized to Q4_K_M GGUF (4.37 GB) for efficient inference over TAMU Faster HPRC.
* Hugging Face (Production): Deployed to a Hugging Face Inference Endpoint with a GPU (NVIDIA T4) and a "scale-to-zero" policy for a fast, cost-effective, and scalable API.
* Azure (CPU Demo): Includes scripts (score.py, conda.yaml) to deploy the model on a low-cost Azure ML CPU Endpoint. (Note: Very slow, 2-5 min/query).


## Known Limitations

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
- [Texas A&M High Performance Research Computing](https://hprc.tamu.edu/)