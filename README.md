# AI-Powered Workplace Investigation Tool


**Capstone Project:** Texas A&M University

**Team Members:**
- Adarsh Kumar
- Dhruvraj Singh Rathore
- Prajnadipta Kundu
- Raj Purohith Arjun 

**Professor:** Dr. Hadi Salman

**Project Timeline:** 14 Weeks (August 26, 2025 - December 12, 2025)


## Overview

This capstone project involves developing an AI-powered tool that guides non-HR managers and supervisors through workplace investigations with consistency, compliance, and legal defensibility. The tool uses Retrieval-Augmented Generation (RAG) with FAISS for rule retrieval and SaulLM-7B for legal reasoning.


### Key Features (Planned)

- **Input** - Plain-language workplace scenarios
- **Output** - Classification: "broken" (violation), "not broken" (compliant), or "uncertain" (needs investigation)

### Technical Stack

- **Language Model:** SaulLM-7B (legal reasoning optimized)
- **Vector Database:** FAISS
- **Framework:** Jupyter Lab on FASTER TAMU
- **Frontend:** Streamlit (planned)
- **Data Sources:** Federal, state, local laws, court rulings, company policies

### Folder Structure

```
ai-workplace-investigation-tool/
├── assets/                         # Images and Data Visualizations
├── data/
│   ├── raw/                        # Source PDF documents
│   │   ├── Texas_LE_Easy_Guide.pdf
│   │   ├── Atlas-Renewable-Energy-Code-of-Conduct.pdf
│   │   ├── FairLaborStandAct.pdf
│   │   └── texas-guidebook-for-employers-2024.pdf
│   └── processed/                  # Processed Data fed to RAG
│   │   ├── _vectors/               # Vector Embeddings & FAISS Index
│   │   ├── clean_text/             # Extracted and cleaned text
│   │   ├── paragraphs/             # Paragraph chunks
│   │   ├── tfidf_terms/            # TF-IDF analysis results
│   └── synthetic/                  # Synthetic Scenarios
├── docs/                           # Documentation and presentations   
├── logs/                           # Logging folder
├── models/                         # Trained model
├── notebooks/                      # Jupyter notebooks for each week
├── resutls/                        # Results from RAG and LLM  
├── src/    
│   ├── app/                        # Main app for Streamlit
│   ├── data_pipeline/    
│   │   └── preprocessor.py         # PDF processing pipeline
│   │   └── build_faiss.py          # Setting FAISS
│   │   └── scenario_generator.py   # Generating Synthetic Scenarios for testing
│   └── model_script/
│   │   └── baseline_classifier.py  # Baseline Classifier Logistic Regression
│   │   └── llm_classifier.py       # LLM Classifier (GPT/Grok)
│   └── retrieval/
│   │   └── ranker.py               # Ranker for RAG
│   │   └── retrieval.py            # Retrieval for RAG
│   └── utils/
│   │   └── logger_config.py        # Logging configuration
│   │   └── metrics.py              # Evaluation metric for model
│   └── main.py                     # Main method to run RAG pipeline and LLM Classifier
└── .env.example                    # environment variable example file
└── LICENSE                         # License to use the software
└── README.md                       # This file
└── requirements.txt                # Module Requirements file

```

## Quick Start

### Prerequisites

```bash
Python 3.10+
pip or conda package managers
```

### Installation

1. Clone the repository:
```bash
git clone https://github.com/adarsh-k-tiwari/ai-workplace-investigation-tool.git
cd ai-workplace-investigation-tool
```

2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate   # On Windows: venv/Scripts/activate
```

3. Install dependencies
```bash
pip install -r requirements.txt
```

4. Create logs directories
```bash
mkdir -p logs
```

### Basic Usage

1. **Preprocess PDFs**:
```bash
python -m src.data_pipeline.preprocess
```

2. **Generate Vector Embeddings**:
```
python -m src.data_pipeline.build_faiss
```

3. **Build Baseline Classifier (if required)**:
```
python -m src.model_script.baseline_classifier
```

4. **Build RAG Pipeline & LLM Classifier**:
```
python -m src.main
```

### Run the Streamlit demo

```bash
cd ai-workplace-investigation-tool
./venv/bin/streamlit run src/app/app.py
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


### Logs
- Detailed processing logs in logs/ directory
- Error tracking and debugging information


### Known Limitations

- OCR not implemented (scanned PDFs may have limited extraction)
- Legal citation parsing is using Regular Expression
- No semantic chunking yet (planned for Week 8)


## License

This project is licensed under the MIT License. See the `LICENSE` file for details. All legal documents are used for educational purposes under fair use guidelines.

## Acknowledgments

- [Atlas Renewable Energy](https://www.atlasrenewableenergy.com/)
- [Occupational Safety and Health Administration](https://www.osha.gov/laws-regs/regulations/standardnumber/1910)
- [Texas Workforce Commission](https://www.twc.texas.gov/)