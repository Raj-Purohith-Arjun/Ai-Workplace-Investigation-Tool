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
│       ├── clean_text/             # Extracted and cleaned text
│       ├── sentences/              # Sentence-level data
│       ├── paragraphs/             # Paragraph chunks
│       ├── tfidf_terms/            # TF-IDF analysis results
│       ├── keyword_hits/           # Domain-specific keyword extraction  
│       └── metadata/               # Processing statistics
├── docs/                           # Documentation and presentations   
├── logs/                           # Logging folder
├── notebooks/                      # Jupyter notebooks for each week
├── src/    
│   ├── app/                        # Main app for Streamlit
│   ├── data_pipeline/    
│   │   └── preprocessor.py         # PDF processing pipeline
│   │   └── build_faiss.py          # Setting FAISS
│   └── models/
│   │   └── saullm_interface.py     # Logging 
│   └── retrieval/
│   │   └── ranker.py               # Ranker for RAG
│   │   └── retrieval.py            # Retrieval for RAG
│   └── utils/
│       └── logger_config.py        # Logging configuration
│       └── metrics.py              # Evaluation metric for model
└── README.md                       # This file
```

## Quick Start

### Prerequisites

```bash
Python 3.10+
pip or conda package managers
Access to FASTER TAMU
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

1. **Generate Telematics Data**:
```bash
python src/data_generator.py
```

2. **Train Risk Scoring Models**:
```bash
python src/risk_prediction.py
```

3. **Calculate Dynamic Pricing**:
```bash
python src/pricing_engine.py
```

## Component Details

### 1. Data Preprocessing (`src/data_pipeline/preprocess.py`)
- Robust PDF Processing & Text Extraction: Multi-file batch processing with comprehensive error handling, page-by-page extraction, file validation, and legal document format preservation across federal laws, state codes, and corporate policies.

- Legal-Domain Text Cleaning & Analysis: Advanced text preprocessing with legal citation preservation, NLTK tokenization, statistical profiling, TF-IDF vectorization for legal vocabulary ranking, and domain-specific keyword extraction with contextual mapping.

- Intelligent Document Segmentation: Context-aware paragraph chunking and sentence-level segmentation optimized for legal document structure, preserving statutory references and maintaining semantic coherence for downstream RAG processing.

- Structured Output & Quality Assurance: Organized multi-format data export (text/CSV/JSON) with type-segregated folder architecture, comprehensive logging, processing audit trails, and quality validation ensuring 100% pipeline success rate.



## Output Files

### Generated Processed Data
- `data/processed/clean_text/{base_file}.txt` - Cleaned text files
- `data/processed/keyword_hits/{base_file}.json` - Keyword extraction files
- `data/processed/metadata/{base_file}.json` - Processing statistics files
- `data/processed/paragraphs/{base_file}.csv` - Paragraph datasets
- `data/processed/sentences/{base_file}.csv` - Sentence datasets 
- `data/processed/tfidf_terms/{base_file}.csv` - TF-IDF analysis files

### Logs
- Detailed processing logs in logs/ directory
- Error tracking and debugging information


### Known Limitations

- OCR not implemented (scanned PDFs may have limited extraction)
- Legal citation parsing is basic (will be enhanced in Week 4)
- No semantic chunking yet (planned for Week 6)


## License

This project is licensed under the MIT License. See the `LICENSE` file for details. All legal documents are used for educational purposes under fair use guidelines.

## Acknowledgments

- [Atlas Renewable Energy](https://www.atlasrenewableenergy.com/)
- [Occupational Safety and Health Administration](https://www.osha.gov/laws-regs/regulations/standardnumber/1910)
- [Texas Workforce Commission](https://www.twc.texas.gov/)
