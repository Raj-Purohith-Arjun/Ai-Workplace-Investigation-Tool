# Import necessary libraries
import os
import re
import json
from collections import Counter

import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
import PyPDF2

# Setup logging
from src.utils.logger_config import logger

# NLTK resources with error handling
def download_nltk_resources():
    """Download required NLTK resources with error handling"""
    resources = ["punkt", "punkt_tab", "stopwords"]
    for resource in resources:
        try:
            nltk.download(resource, quiet=True)
            logger.info(f"Successfully downloaded NLTK resource: {resource}")
        except Exception as e:
            logger.error(f"Failed to download NLTK resource {resource}: {str(e)}")
            raise

# Download NLTK resources
try:
    download_nltk_resources()
except Exception as e:
    logger.error(f"Critical error downloading NLTK resources: {str(e)}")
    raise


class Preprocessor:
    def __init__(self, pdf_path, out_dir="data/processed", keywords=None):
        """
        Initialize the Preprocessor with error handling
        
        Args:
            pdf_path (str): Path to the PDF file
            out_dir (str): Output directory for processed files
            keywords (list): List of keywords to search for
        """
        try:
            self.pdf_path = pdf_path
            self.out_dir = out_dir
            self.keywords = keywords or ["policy", "violation", "employee"]

            # Containers
            self.raw_text = ""
            self.clean_text = ""
            self.sentences = []
            self.words_filtered = []
            self.stats = {}
            self.paragraphs = []
            self.pages_data = []  # Store page-by-page data
            self.tfidf_df = pd.DataFrame()
            self.keyword_hits = {}

            # Validate inputs
            if not os.path.exists(pdf_path):
                raise FileNotFoundError(f"PDF file not found: {pdf_path}")
            
            # Create output directory
            os.makedirs(out_dir, exist_ok=True)
            logger.info(f"Preprocessor initialized for: {pdf_path}")
            
        except Exception as e:
            logger.error(f"Error initializing Preprocessor: {str(e)}")
            raise

    def extract_pdf_text(self):
        """Extract text from PDF WITH page numbers"""
        try:
            logger.info(f"Starting PDF text extraction from: {self.pdf_path}")
            
            if not os.path.exists(self.pdf_path):
                raise FileNotFoundError(f"PDF file not found: {self.pdf_path}")
            
            if os.path.getsize(self.pdf_path) == 0:
                raise ValueError(f"PDF file is empty: {self.pdf_path}")
            
            with open(self.pdf_path, "rb") as f:
                try:
                    reader = PyPDF2.PdfReader(f)
                    
                    if len(reader.pages) == 0:
                        raise ValueError(f"PDF has no pages: {self.pdf_path}")
                    
                    # Store text with page numbers
                    self.pages_data = []
                    
                    for page_num, page in enumerate(reader.pages, start=1):
                        try:
                            page_text = page.extract_text()
                            if page_text:
                                self.pages_data.append({
                                    'page_number': page_num,
                                    'text': page_text
                                })
                            else:
                                logger.warning(f"No text extracted from page {page_num}")
                        except Exception as e:
                            logger.warning(f"Error extracting text from page {page_num}: {str(e)}")
                            continue
                    
                    # Also keep raw_text for compatibility
                    self.raw_text = "\n".join([p['text'] for p in self.pages_data])
                    
                    if not self.raw_text.strip():
                        raise ValueError(f"No text could be extracted from PDF: {self.pdf_path}")
                    
                    logger.info(f"Successfully extracted {len(self.pages_data)} pages")
                    
                except PyPDF2.PdfReadError as e:
                    logger.error(f"PDF read error: {str(e)}")
                    raise ValueError(f"Corrupted or invalid PDF file: {self.pdf_path}")
                except Exception as e:
                    logger.error(f"Unexpected error reading PDF: {str(e)}")
                    raise
                    
        except FileNotFoundError as e:
            logger.error(f"File not found: {str(e)}")
            raise
        except ValueError as e:
            logger.error(f"Value error in PDF extraction: {str(e)}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error in PDF extraction: {str(e)}")
            raise
        
        return self

    def clean(self):
        """Clean extracted text with error handling"""
        try:
            logger.info("Starting text cleaning...")
            
            if not self.raw_text:
                raise ValueError("No raw text available for cleaning. Run extract_pdf_text() first.")
            
            # Clean multiple spaces and tabs
            text = re.sub(r"[ \t]+", " ", self.raw_text)
            
            # Clean excessive newlines
            text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
            
            # Remove non-printable characters except common whitespace
            text = re.sub(r'[^\x20-\x7E\n\r\t]', '', text)
            
            self.clean_text = text.strip()
            
            if not self.clean_text:
                raise ValueError("Text cleaning resulted in empty content")
            
            logger.info(f"Text cleaning completed. Cleaned text length: {len(self.clean_text)}")
            
        except ValueError as e:
            logger.error(f"Value error in text cleaning: {str(e)}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error in text cleaning: {str(e)}")
            raise
        
        return self

    def tokenize(self):
        """Tokenize text and generate statistics with error handling"""
        try:
            logger.info("Starting tokenization...")
            
            if not self.clean_text:
                raise ValueError("No clean text available for tokenization. Run clean() first.")
            
            # Sentence tokenization
            try:
                sentences = sent_tokenize(self.clean_text)
                if not sentences:
                    raise ValueError("No sentences found during tokenization")
            except Exception as e:
                logger.error(f"Error in sentence tokenization: {str(e)}")
                # Fallback: split by periods
                sentences = [s.strip() for s in self.clean_text.split('.') if s.strip()]
                logger.warning("Using fallback sentence splitting method")
            
            # Word tokenization
            try:
                words = word_tokenize(self.clean_text.lower())
                if not words:
                    raise ValueError("No words found during tokenization")
            except Exception as e:
                logger.error(f"Error in word tokenization: {str(e)}")
                # Fallback: simple split
                words = self.clean_text.lower().split()
                logger.warning("Using fallback word splitting method")
            
            # Get stopwords
            try:
                stop_words = set(stopwords.words("english"))
            except Exception as e:
                logger.warning(f"Error loading stopwords: {str(e)}. Using default set.")
                stop_words = set(['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'])
            
            # Filter words
            try:
                alpha_words = [w for w in words if w.isalpha() and len(w) > 1]
                self.words_filtered = [w for w in alpha_words if w not in stop_words]
            except Exception as e:
                logger.error(f"Error filtering words: {str(e)}")
                self.words_filtered = words  # Use all words as fallback
            
            self.sentences = sentences
            
            # Calculate statistics safely
            try:
                self.stats = {
                    "total_sentences": len(sentences),
                    "total_words": len(words),
                    "alpha_words": len(alpha_words) if 'alpha_words' in locals() else len(words),
                    "filtered_words": len(self.words_filtered),
                    "avg_sentence_length": len(words) / max(len(sentences), 1),
                    "avg_word_length": np.mean([len(w) for w in words]) if words else 0,
                }
            except Exception as e:
                logger.error(f"Error calculating statistics: {str(e)}")
                self.stats = {"error": "Could not calculate statistics"}
            
            logger.info(f"Tokenization completed. Stats: {self.stats}")
            
        except ValueError as e:
            logger.error(f"Value error in tokenization: {str(e)}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error in tokenization: {str(e)}")
            raise
        
        return self

    def chunk_paragraphs(self, min_len=50):
        """Chunk text into paragraphs with page tracking and error handling"""
        try:
            logger.info("Starting paragraph chunking with page tracking...")
            
            if not hasattr(self, 'pages_data') or not self.pages_data:
                raise ValueError("No pages_data available. Run extract_pdf_text() first.")
            
            if min_len < 1:
                logger.warning("min_len should be positive. Setting to default value of 50.")
                min_len = 50
            
            self.paragraphs = []
            
            # Process each page separately to maintain page numbers
            for page_data in self.pages_data:
                page_num = page_data['page_number']
                page_text = page_data['text']
                
                # Try paragraph splitting first
                try:
                    page_paragraphs = [p.strip() for p in page_text.split("\n\n") if len(p.strip()) > min_len]
                except Exception as e:
                    logger.error(f"Error splitting paragraphs on page {page_num}: {str(e)}")
                    page_paragraphs = []
                
                # Fallback to sentence grouping if not enough paragraphs on this page
                if len(page_paragraphs) < 2:
                    logger.debug(f"Page {page_num}: Only {len(page_paragraphs)} paragraphs found, using sentence grouping")
                    
                    try:
                        # Tokenize sentences for this page
                        page_sentences = sent_tokenize(page_text)
                        
                        page_paragraphs = []
                        current_group = []
                        
                        for i, s in enumerate(page_sentences):
                            current_group.append(s)
                            if len(current_group) >= 3 or i == len(page_sentences) - 1:
                                para = " ".join(current_group)
                                if len(para) > min_len:
                                    page_paragraphs.append(para)
                                current_group = []
                                
                    except Exception as e:
                        logger.error(f"Error in sentence grouping for page {page_num}: {str(e)}")
                        # Last resort: use whole page if it's long enough
                        if len(page_text) > min_len:
                            page_paragraphs = [page_text]
                
                # Add paragraphs with page number metadata
                for para_text in page_paragraphs:
                    self.paragraphs.append({
                        'text': para_text,
                        'page_number': page_num,
                        'source_file': os.path.basename(self.pdf_path)
                    })
            
            if not self.paragraphs:
                raise ValueError("No paragraphs could be created from the text")
            
            logger.info(f"Successfully created {len(self.paragraphs)} paragraphs across {len(self.pages_data)} pages")
            
        except ValueError as e:
            logger.error(f"Value error in paragraph chunking: {str(e)}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error in paragraph chunking: {str(e)}")
            raise
        
        return self

    def run_tfidf(self, min_df=2, max_df=0.8, max_features=1000):
        """Run TF-IDF analysis with error handling"""
        try:
            logger.info("Starting TF-IDF analysis...")
            
            if not self.paragraphs:
                raise ValueError("No paragraphs available for TF-IDF. Run chunk_paragraphs() first.")
            
            # Extract text from paragraph dictionaries
            paragraph_texts = [p['text'] if isinstance(p, dict) else p for p in self.paragraphs]
            
            if len(paragraph_texts) < min_df:
                logger.warning(f"Number of paragraphs ({len(paragraph_texts)}) is less than min_df ({min_df}). Adjusting min_df to 1.")
                min_df = 1
            
            # Validate parameters
            if not (0 < max_df <= 1):
                logger.warning(f"Invalid max_df value: {max_df}. Setting to 0.8")
                max_df = 0.8
            
            if max_features < 1:
                logger.warning(f"Invalid max_features value: {max_features}. Setting to 1000")
                max_features = 1000
            
            try:
                vectorizer = TfidfVectorizer(
                    max_features=max_features,
                    stop_words="english",
                    ngram_range=(1, 2),
                    min_df=min_df,
                    max_df=max_df,
                )
                
                tfidf_matrix = vectorizer.fit_transform(paragraph_texts)
                feature_names = vectorizer.get_feature_names_out()
                
                if tfidf_matrix.shape[1] == 0:
                    raise ValueError("TF-IDF vectorization resulted in no features")
                
                # Calculate mean scores safely
                try:
                    mean_scores = np.mean(tfidf_matrix.toarray(), axis=0)
                    self.tfidf_df = pd.DataFrame({
                        "term": feature_names, 
                        "score": mean_scores
                    }).sort_values("score", ascending=False)
                except Exception as e:
                    logger.error(f"Error calculating TF-IDF scores: {str(e)}")
                    # Create a basic dataframe with feature names only
                    self.tfidf_df = pd.DataFrame({
                        "term": feature_names,
                        "score": [0.0] * len(feature_names)
                    })
                
                logger.info(f"TF-IDF analysis completed. Found {len(feature_names)} features.")
                
            except ValueError as e:
                if "empty vocabulary" in str(e).lower():
                    logger.error("TF-IDF failed due to empty vocabulary. Text might be too short or repetitive.")
                    self.tfidf_df = pd.DataFrame(columns=["term", "score"])
                else:
                    raise
            except Exception as e:
                logger.error(f"Error in TF-IDF vectorization: {str(e)}")
                self.tfidf_df = pd.DataFrame(columns=["term", "score"])
                
        except ValueError as e:
            logger.error(f"Value error in TF-IDF analysis: {str(e)}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error in TF-IDF analysis: {str(e)}")
            raise
        
        return self

    def find_keywords(self):
        """Find keywords in text with error handling"""
        try:
            logger.info("Starting keyword search...")
            
            if not self.clean_text:
                raise ValueError("No clean text available for keyword search. Run clean() first.")
            
            if not self.keywords:
                logger.warning("No keywords provided for search")
                self.keyword_hits = {}
                return self
            
            try:
                lines = self.clean_text.split("\n")
                if not lines:
                    raise ValueError("No lines found in clean text")
            except Exception as e:
                logger.error(f"Error splitting text into lines: {str(e)}")
                lines = [self.clean_text]  # Use entire text as single line
            
            keyword_hits = {}
            
            for kw in self.keywords:
                try:
                    if not kw or not isinstance(kw, str):
                        logger.warning(f"Invalid keyword: {kw}")
                        continue
                    
                    contexts = []
                    kw_lower = kw.lower()
                    
                    for i, line in enumerate(lines):
                        try:
                            if kw_lower in line.lower():
                                # Get context around the keyword
                                start_idx = max(0, i - 2)
                                end_idx = min(len(lines), i + 3)
                                context_lines = lines[start_idx:end_idx]
                                context = " ".join(context_lines).strip()
                                
                                if context and len(context) > len(kw):  # Avoid duplicate single keywords
                                    contexts.append(context)
                                    
                        except Exception as e:
                            logger.warning(f"Error processing line {i} for keyword '{kw}': {str(e)}")
                            continue
                    
                    if contexts:
                        # Limit to top 3 contexts to avoid overwhelming output
                        keyword_hits[kw] = contexts[:3]
                        logger.debug(f"Found {len(contexts)} contexts for keyword '{kw}'")
                    
                except Exception as e:
                    logger.error(f"Error searching for keyword '{kw}': {str(e)}")
                    continue
            
            self.keyword_hits = keyword_hits
            logger.info(f"Keyword search completed. Found hits for {len(keyword_hits)} keywords.")
            
        except ValueError as e:
            logger.error(f"Value error in keyword search: {str(e)}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error in keyword search: {str(e)}")
            raise
        
        return self

    def save_outputs(self):
        """Save all outputs with page numbers included"""
        file_basename = os.path.splitext(os.path.basename(self.pdf_path))[0]

        try:
            logger.info("Starting to save outputs...")
            
            # Create subdirectories
            for subdir in ['clean_text', 'paragraphs', 'tfidf_terms', 'keyword_hits', 'metadata']:
                os.makedirs(os.path.join(self.out_dir, subdir), exist_ok=True)
            
            saved_files = []
            
            # Save clean text
            try:
                if self.clean_text:
                    clean_text_path = os.path.join(self.out_dir, "clean_text", f"{file_basename}.txt")
                    with open(clean_text_path, "w", encoding='utf-8') as f:
                        f.write(self.clean_text)
                    saved_files.append("clean_text")
                    logger.debug("Saved clean text")
            except Exception as e:
                logger.error(f"Error saving clean text: {str(e)}")
            
            # Save sentences
            try:
                if self.sentences:
                    sentences_path = os.path.join(self.out_dir, "sentences", f"{file_basename}.csv")
                    sentences_df = pd.DataFrame({"sentence": self.sentences})
                    sentences_df.to_csv(sentences_path, index=False, encoding='utf-8')
                    saved_files.append("sentences")
                    logger.debug("Saved sentences")
            except Exception as e:
                logger.error(f"Error saving sentences: {str(e)}")
            
            # Save paragraphs WITH PAGE NUMBERS
            try:
                if self.paragraphs:
                    paragraphs_path = os.path.join(self.out_dir, "paragraphs", f"{file_basename}.csv")
                    
                    # Handle both old format (list of strings) and new format (list of dicts)
                    if isinstance(self.paragraphs[0], dict):
                        # New format with page numbers
                        paragraphs_df = pd.DataFrame([
                            {
                                'paragraph': p['text'],
                                'page_number': p['page_number'],
                                'source_file': p['source_file']
                            }
                            for p in self.paragraphs
                        ])
                    else:
                        # Old format (backward compatibility)
                        paragraphs_df = pd.DataFrame({"paragraph": self.paragraphs})
                    
                    paragraphs_df.to_csv(paragraphs_path, index=False, encoding='utf-8')
                    saved_files.append("paragraphs")
                    logger.debug("Saved paragraphs with page numbers")
            except Exception as e:
                logger.error(f"Error saving paragraphs: {str(e)}")
            
            # Save TF-IDF results
            try:
                if not self.tfidf_df.empty:
                    tfidf_path = os.path.join(self.out_dir, "tfidf_terms", f"{file_basename}.csv")
                    self.tfidf_df.to_csv(tfidf_path, index=False, encoding='utf-8')
                    saved_files.append("tfidf_terms")
                    logger.debug("Saved TF-IDF terms")
            except Exception as e:
                logger.error(f"Error saving TF-IDF terms: {str(e)}")
            
            # Save keyword hits
            try:
                keyword_hits_path = os.path.join(self.out_dir, "keyword_hits", f"{file_basename}.json")
                with open(keyword_hits_path, "w", encoding='utf-8') as f:
                    json.dump(self.keyword_hits, f, indent=2, ensure_ascii=False)
                saved_files.append("keyword_hits")
                logger.debug("Saved keyword hits")
            except Exception as e:
                logger.error(f"Error saving keyword hits: {str(e)}")
            
            # Save processing statistics
            try:
                stats_path = os.path.join(self.out_dir, "metadata", f"{file_basename}.json")
                with open(stats_path, "w", encoding='utf-8') as f:
                    json.dump(self.stats, f, indent=2, ensure_ascii=False)
                saved_files.append("metadata")
                logger.debug("Saved processing statistics")
            except Exception as e:
                logger.error(f"Error saving processing statistics: {str(e)}")
            
            if saved_files:
                logger.info(f"Successfully saved {len(saved_files)} outputs: {', '.join(saved_files)}")
            else:
                logger.warning("No files were saved successfully")
                
        except Exception as e:
            logger.error(f"Unexpected error in save_outputs: {str(e)}")
            raise
        
        return self

    def preprocess(self):
        """Run the full preprocessing pipeline with comprehensive error handling"""
        try:
            logger.info("Starting full preprocessing pipeline...")
            
            pipeline_steps = [
                ("PDF Text Extraction", self.extract_pdf_text),
                ("Text Cleaning", self.clean),
                # ("Tokenization", self.tokenize),
                ("Paragraph Chunking", self.chunk_paragraphs),
                # ("TF-IDF Analysis", self.run_tfidf),
                # ("Keyword Search", self.find_keywords),
                ("Save Outputs", self.save_outputs)
            ]
            
            completed_steps = []
            
            for step_name, step_function in pipeline_steps:
                try:
                    logger.info(f"Executing step: {step_name}")
                    step_function()
                    completed_steps.append(step_name)
                    logger.info(f"✓ Completed step: {step_name}")
                except Exception as e:
                    logger.error(f"✗ Failed step: {step_name} - {str(e)}")
                    # Continue with next steps for partial processing
                    continue
            
            if len(completed_steps) == len(pipeline_steps):
                logger.info("✓ Full preprocessing pipeline completed successfully!")
            else:
                logger.warning(f"Preprocessing completed with {len(completed_steps)}/{len(pipeline_steps)} successful steps")
                logger.info(f"Completed steps: {', '.join(completed_steps)}")
            
        except Exception as e:
            logger.error(f"Critical error in preprocessing pipeline: {str(e)}")
            raise
        
        return self


if __name__ == "__main__":
    # List of PDF files to process
    pdf_files = [
        'data/raw/Texas_LE_Easy_Guide.pdf',
        'data/raw/Atlas-Renewable-Energy-Code-of-Conduct.pdf',
        'data/raw/FairLaborStandAct.pdf',
        'data/raw/texas-guidebook-for-employers-2024.pdf'
    ]
    
    logger.info("Starting preprocessing pipeline for multiple files...")
    
    successful_files = []
    failed_files = []
    
    for file in pdf_files:
        try:
            logger.info(f"Processing file: {file}")
            
            if not os.path.exists(file):
                logger.error(f"File not found: {file}")
                failed_files.append((file, "File not found"))
                continue
            
            processor = Preprocessor(file)
            processor.preprocess()
            
            successful_files.append(file)
            logger.info(f"Successfully completed processing for: {file}")
            
        except Exception as e:
            logger.error(f"Failed to process {file}: {str(e)}")
            failed_files.append((file, str(e)))
            continue
    
    # Final summary
    logger.info("="*60)
    logger.info("PREPROCESSING PIPELINE SUMMARY")
    logger.info("="*60)
    logger.info(f"Total files processed: {len(pdf_files)}")
    logger.info(f"Successful: {len(successful_files)}")
    logger.info(f"Failed: {len(failed_files)}")
    logger.info("Preprocessing pipeline completed!")