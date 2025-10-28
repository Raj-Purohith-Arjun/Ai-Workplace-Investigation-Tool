# FAISS Component
"""
Vector Database Builder
Builds FAISS vector database from preprocessed legal documents
"""
# Importing standard libraries
import os
import json
import pickle
import hashlib
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict
import datetime
import re

import numpy as np
import pandas as pd 
import faiss 
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import nltk
from nltk.tokenize import sent_tokenize

# Setup logging
from src.utils.logger_config import logger

# Download NLTK punkt for sentence tokenization
try:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
except:
    logger.warning("Could not download NLTK punkt")

@dataclass
class Chunk:
    """Enhanced chunk structure for legal RAG with page numbers"""
    chunk_id: str
    content: str
    source_file: str
    chunk_index: int
    page_number: int
    policy_layer: str  # NEW: "federal", "state", or "company"
    metadata: Dict
    
    def to_dict(self) -> Dict:
        """Convert to dict for JSON serialization"""
        return {
            'chunk_id': self.chunk_id,
            'content': self.content,
            'source_file': self.source_file,
            'chunk_index': self.chunk_index,
            'page_number': self.page_number,
            'policy_layer': self.policy_layer,  # NEW
            # 'metadata': self._serialize_metadata(self.metadata)
        }
    
    def _serialize_metadata(self, metadata: Dict) -> Dict:
        """Ensure metadata is JSON serializable"""
        serialized = {}
        for key, value in metadata.items():
            if isinstance(value, (datetime.datetime, datetime.date)):
                serialized[key] = value.isoformat()
            elif isinstance(value, (np.integer, np.int64, np.int32)):
                serialized[key] = int(value)
            elif isinstance(value, (np.floating, np.float64, np.float32)):
                serialized[key] = float(value)
            elif isinstance(value, dict):
                serialized[key] = self._serialize_metadata(value)
            else:
                serialized[key] = value
        return serialized

class FAISSBuilder:
    """
    FAISS Vector Database Builder
    Builds optimized vector database for legal document retrieval
    """
    
    def __init__(self, 
                 processed_data_dir: str = "data/processed",
                 output_dir: str = "data/processed/_vectors",
                 embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
                 chunk_size: int = 512,
                 overlap: int = 64):
        """
        Initialize FAISS builder
        
        Args:
            processed_data_dir: Directory with preprocessed data (flat structure)
            output_dir: Output directory for vector database
            embedding_model: Sentence transformer model name
            chunk_size: Target chunk size in tokens
            overlap: Overlap between chunks in tokens
        """
        try:
            self.processed_data_dir = processed_data_dir
            self.output_dir = output_dir
            self.chunk_size = chunk_size
            self.overlap = overlap
            self.embedding_model_name = embedding_model
            
            # Initialize embedding model
            logger.info(f"Loading embedding model: {embedding_model}")
            self.embedding_model = SentenceTransformer(embedding_model)
            self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
            
            # Data containers
            self.chunks: List[Chunk] = []
            self.embeddings: Optional[np.ndarray] = None
            self.faiss_index: Optional[faiss.Index] = None
            self.chunk_metadata: pd.DataFrame = pd.DataFrame()
            
            # Global chunk counter
            self._global_chunk_counter = 0
            
            # Policy layer mapping based on file names
            self.policy_layer_mapping = {
                'fairlabor': 'federal',
                'fairlaborstandact': 'federal',
                'texas': 'state',
                'texas_le': 'state',
                'atlas': 'company',
                'atlas-renewable-energy-code-of-conduct': 'company',
            }
            
            # Legal patterns for enhanced chunking
            self.legal_patterns = {
                'statutes': r'(?i)(?:tex\.|texas)\s+(?:labor|gov\'?t|health|educ|civ|pen)\s+code\s+§\s*[\d.]+[a-z]*(?:\([a-z0-9]+\))?',
                'case_citations': r'\b[\w\s.&]+\s+v\.\s+[\w\s.&]+,\s+\d+\s+(?:S\.W\.\d*d|F\.\s*Supp\.|F\.\d*d)\s+\d+',
                'section_headers': r'(?:^|\n\n)([A-Z][A-Za-z\s&/,\'-]{3,50})(?:\n|$)',
                'monetary_amounts': r'\$[\d,]+(?:\.\d{2})?',
                'time_periods': r'\b\d+[\s-](?:day|week|month|year|hour)s?\b'
            }
            
            # Create output directories
            os.makedirs(output_dir, exist_ok=True)
            os.makedirs(os.path.join(output_dir, "index"), exist_ok=True)
            os.makedirs(os.path.join(output_dir, "metadata"), exist_ok=True)
            
            logger.info(f"FAISS Builder initialized with {self.embedding_dim}d embeddings")
            
        except Exception as e:
            logger.error(f"Error initializing FAISS Builder: {str(e)}")
            raise
    
    def load_preprocessed_data(self) -> 'FAISSBuilder':
        """Load preprocessed data with page numbers"""
        try:
            logger.info("Loading preprocessed legal documents...")
            
            all_chunks = []
            
            # Find all paragraph CSV files
            paragraphs_dir = os.path.join(self.processed_data_dir, "paragraphs")
            
            if not os.path.exists(paragraphs_dir):
                raise ValueError(f"Paragraphs directory not found: {paragraphs_dir}")
            
            csv_files = [f for f in os.listdir(paragraphs_dir) if f.endswith('.csv')]
            
            if not csv_files:
                raise ValueError(f"No CSV files found in {paragraphs_dir}")
            
            logger.info(f"Found {len(csv_files)} preprocessed documents")
            
            for csv_file in tqdm(csv_files, desc="Processing documents"):
                try:
                    file_name = os.path.splitext(csv_file)[0]
                    chunks = self._process_document(file_name)
                    all_chunks.extend(chunks)
                    logger.debug(f"Processed {file_name}: {len(chunks)} chunks")
                except Exception as e:
                    logger.error(f"Error processing {file_name}: {str(e)}")
                    continue
            
            self.chunks = all_chunks
            logger.info(f"Loaded {len(all_chunks)} total chunks from {len(csv_files)} documents")
            
        except Exception as e:
            logger.error(f"Error loading preprocessed data: {str(e)}")
            raise
        
        return self
    
    def _determine_policy_layer(self, file_name: str) -> str:
        """Determine policy layer based on file name"""
        try:
            file_name_lower = file_name.lower().replace('-', '').replace('_', '')
            
            for key, layer in self.policy_layer_mapping.items():
                if key in file_name_lower:
                    logger.debug(f"File '{file_name}' mapped to policy layer: {layer}")
                    return layer
            
            # Default to state if unclear
            logger.warning(f"Could not determine policy layer for '{file_name}', defaulting to 'state'")
            return 'state'
            
        except Exception as e:
            logger.error(f"Error determining policy layer: {str(e)}")
            return 'state'
    
    def _process_document(self, file_name: str) -> List[Chunk]:
        """Process a single preprocessed document with page numbers"""
        try:
            chunks = []
            
            # Determine policy layer for this document
            policy_layer = self._determine_policy_layer(file_name)
            
            # Load paragraphs with page numbers
            paragraphs_file = os.path.join(self.processed_data_dir, "paragraphs", f"{file_name}.csv")
            
            if not os.path.exists(paragraphs_file):
                raise FileNotFoundError(f"Paragraphs file not found: {paragraphs_file}")
            
            paragraphs_df = pd.read_csv(paragraphs_file)
            
            # Check if page_number column exists
            has_page_numbers = 'page_number' in paragraphs_df.columns
            
            # Load metadata if available
            metadata_file = os.path.join(self.processed_data_dir, "metadata", f"{file_name}.json")
            doc_metadata = {}
            if os.path.exists(metadata_file):
                with open(metadata_file, 'r', encoding='utf-8') as f:
                    doc_metadata = json.load(f)
            
            # Process each paragraph
            for idx, row in paragraphs_df.iterrows():
                paragraph = row['paragraph']
                page_number = int(row['page_number']) if has_page_numbers and pd.notna(row.get('page_number')) else None
                
                # Skip very short paragraphs
                if len(str(paragraph).split()) < 10:
                    continue
                
                # Extract legal metadata
                legal_metadata = self._extract_legal_metadata(str(paragraph))
                chunk_type = self._classify_chunk_type(str(paragraph))
                
                # Create chunks (with or without splitting)
                if len(str(paragraph).split()) > self.chunk_size:
                    sub_chunks = self._split_long_paragraph(
                        str(paragraph), idx, file_name, legal_metadata, 
                        chunk_type, doc_metadata, page_number, policy_layer
                    )
                    chunks.extend(sub_chunks)
                else:
                    chunk_id = self._generate_chunk_id(file_name, idx, str(paragraph))
                    
                    metadata = {
                        'paragraph_index': int(idx),
                        'page_number': page_number,
                        'chunk_type': chunk_type,
                        'legal_entities': legal_metadata,
                        'created_at': datetime.datetime.now().isoformat()
                    }
                    
                    chunk = Chunk(
                        chunk_id=chunk_id,
                        content=str(paragraph),
                        source_file=file_name,
                        chunk_index=self._global_chunk_counter,
                        page_number=page_number,
                        policy_layer=policy_layer,  # NEW
                        metadata=metadata
                    )
                    
                    chunks.append(chunk)
                    self._global_chunk_counter += 1
            
            return chunks
            
        except Exception as e:
            logger.error(f"Error processing document {file_name}: {str(e)}")
            return []
    
    def _split_long_paragraph(self, paragraph: str, para_idx: int, source_file: str, 
                             legal_metadata: Dict, chunk_type: str, doc_metadata: Dict,
                             page_number: Optional[int] = None, policy_layer: str = "state") -> List[Chunk]:
        """Split long paragraphs into overlapping chunks, preserving page number"""
        try:
            chunks = []
            
            # Use NLTK sentence tokenizer
            try:
                sentences = sent_tokenize(paragraph)
            except:
                sentences = paragraph.split('. ')
                sentences = [s.strip() + '.' if not s.endswith('.') else s.strip() for s in sentences]
            
            current_chunk_sentences = []
            current_token_count = 0
            sub_chunk_idx = 0
            
            for sent_idx, sentence in enumerate(sentences):
                sentence = sentence.strip()
                sentence_tokens = len(sentence.split())
                
                if current_token_count + sentence_tokens > self.chunk_size and current_chunk_sentences:
                    # Create chunk
                    chunk_content = ' '.join(current_chunk_sentences)
                    chunk_id = self._generate_chunk_id(source_file, para_idx, chunk_content, sub_chunk_idx)
                    
                    metadata = {
                        'paragraph_index': para_idx,
                        'sub_chunk_index': sub_chunk_idx,
                        'page_number': page_number,
                        'chunk_type': chunk_type,
                        'word_count': current_token_count,
                        'char_count': len(chunk_content),
                        'legal_entities': legal_metadata,
                        'document_metadata': doc_metadata,
                        'is_split_chunk': True,
                        'created_at': datetime.datetime.now().isoformat()
                    }
                    
                    chunk = Chunk(
                        chunk_id=chunk_id,
                        content=chunk_content,
                        source_file=source_file,
                        chunk_index=self._global_chunk_counter,
                        page_number=page_number,
                        policy_layer=policy_layer,  # NEW
                        metadata=metadata
                    )
                    
                    chunks.append(chunk)
                    self._global_chunk_counter += 1
                    
                    # Create overlap
                    if self.overlap > 0:
                        overlap_sentences = []
                        overlap_token_count = 0
                        
                        for sent in reversed(current_chunk_sentences):
                            sent_tokens = len(sent.split())
                            if overlap_token_count + sent_tokens <= self.overlap:
                                overlap_sentences.insert(0, sent)
                                overlap_token_count += sent_tokens
                            else:
                                break
                        
                        current_chunk_sentences = overlap_sentences + [sentence]
                        current_token_count = overlap_token_count + sentence_tokens
                    else:
                        current_chunk_sentences = [sentence]
                        current_token_count = sentence_tokens
                    
                    sub_chunk_idx += 1
                else:
                    current_chunk_sentences.append(sentence)
                    current_token_count += sentence_tokens
            
            # Handle final chunk
            if current_chunk_sentences:
                chunk_content = ' '.join(current_chunk_sentences)
                chunk_id = self._generate_chunk_id(source_file, para_idx, chunk_content, sub_chunk_idx)
                
                metadata = {
                    'paragraph_index': para_idx,
                    'sub_chunk_index': sub_chunk_idx,
                    'page_number': page_number,
                    'chunk_type': chunk_type,
                    'word_count': current_token_count,
                    'char_count': len(chunk_content),
                    'legal_entities': legal_metadata,
                    'document_metadata': doc_metadata,
                    'is_split_chunk': True,
                    'is_final_chunk': True,
                    'created_at': datetime.datetime.now().isoformat()
                }
                
                chunk = Chunk(
                    chunk_id=chunk_id,
                    content=chunk_content,
                    source_file=source_file,
                    chunk_index=self._global_chunk_counter,
                    page_number=page_number,
                    policy_layer=policy_layer,  # NEW
                    metadata=metadata
                )
                
                chunks.append(chunk)
                self._global_chunk_counter += 1
            
            return chunks
            
        except Exception as e:
            logger.error(f"Error splitting long paragraph: {str(e)}")
            return []
    
    def _extract_legal_metadata(self, text: str) -> Dict:
        """Extract legal entities and metadata from text"""
        try:
            metadata = {
                'statutes': [],
                'case_citations': [],
                'monetary_amounts': [],
                'time_periods': [],
                'section_headers': []
            }
            
            for entity_type, pattern in self.legal_patterns.items():
                matches = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
                if matches:
                    cleaned_matches = list(set([m.strip() for m in matches if m.strip()]))
                    metadata[entity_type] = cleaned_matches[:10]
            
            return metadata
            
        except Exception as e:
            logger.error(f"Error extracting legal metadata: {str(e)}")
            return {k: [] for k in ['statutes', 'case_citations', 'monetary_amounts', 'time_periods', 'section_headers']}
    
    def _classify_chunk_type(self, text: str) -> str:
        """Classify the type of legal content in the chunk"""
        try:
            text_lower = text.lower()
            
            if any(term in text_lower for term in ['§', 'section', 'subsection', 'chapter']):
                return 'statute'
            elif ' v. ' in text and any(term in text for term in ['S.W.', 'F.Supp.', 'F.2d', 'F.3d']):
                return 'case_law'
            elif any(term in text_lower for term in ['policy', 'procedure', 'handbook', 'code of conduct']):
                return 'policy'
            elif any(term in text_lower for term in ['definition', 'means', 'shall mean', 'refers to']):
                return 'definition'
            elif any(term in text_lower for term in ['violation', 'penalty', 'fine', 'sanction', 'prohibited']):
                return 'enforcement'
            elif any(term in text_lower for term in ['employee', 'employer', 'workplace', 'employment']):
                return 'employment_law'
            else:
                return 'general'
                
        except Exception as e:
            logger.error(f"Error classifying chunk type: {str(e)}")
            return 'general'
    
    def _generate_chunk_id(self, source_file: str, para_idx: int, content: str, sub_idx: int = 0) -> str:
        """Generate unique chunk ID"""
        try:
            id_string = f"{source_file}_{para_idx}_{sub_idx}_{content[:50]}"
            chunk_id = hashlib.md5(id_string.encode()).hexdigest()[:16]
            return f"chunk_{chunk_id}"
        except Exception as e:
            logger.error(f"Error generating chunk ID: {str(e)}")
            return f"chunk_error_{para_idx}_{sub_idx}"
    
    def generate_embeddings(self, batch_size: int = 32) -> 'FAISSBuilder':
        """Generate embeddings for all chunks"""
        try:
            logger.info("Generating embeddings...")
            
            if not self.chunks:
                raise ValueError("No chunks available. Load data first.")
            
            texts = [chunk.content for chunk in self.chunks]
            
            logger.info(f"Processing {len(texts)} chunks in batches of {batch_size}")
            embeddings = self.embedding_model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=True
            )
            
            self.embeddings = embeddings.astype(np.float32)
            
            logger.info(f"Generated {embeddings.shape[0]} embeddings of dimension {embeddings.shape[1]}")
            
        except Exception as e:
            logger.error(f"Error generating embeddings: {str(e)}")
            raise
        
        return self
    
    def build_faiss_index(self, index_type: str = "flat") -> 'FAISSBuilder':
        """Build FAISS index for vector similarity search"""
        try:
            logger.info(f"Building FAISS index (type: {index_type})...")
            
            if self.embeddings is None:
                raise ValueError("No embeddings available. Generate embeddings first.")
            
            embeddings = self.embeddings
            
            if index_type == "flat":
                index = faiss.IndexFlatIP(self.embedding_dim)
            elif index_type == "ivf":
                nlist = min(100, len(self.chunks) // 10)
                quantizer = faiss.IndexFlatIP(self.embedding_dim)
                index = faiss.IndexIVFFlat(quantizer, self.embedding_dim, nlist)
                index.train(embeddings)
            elif index_type == "hnsw":
                index = faiss.IndexHNSWFlat(self.embedding_dim, 32)
                index.hnsw.efConstruction = 40
            else:
                raise ValueError(f"Unsupported index type: {index_type}")
            
            index.add(embeddings)
            
            self.faiss_index = index
            logger.info(f"FAISS index built with {index.ntotal} vectors")
            
        except Exception as e:
            logger.error(f"Error building FAISS index: {str(e)}")
            raise
        
        return self
    
    def create_metadata_dataframe(self) -> 'FAISSBuilder':
        """Create searchable metadata dataframe with page numbers"""
        try:
            logger.info("Creating metadata dataframe...")
            
            metadata_rows = []
            for chunk in self.chunks:
                row = {
                    'chunk_id': chunk.chunk_id,
                    'source_file': chunk.source_file,
                    'chunk_index': chunk.chunk_index,
                    'page_number': chunk.page_number,  # Added
                    'policy_layer': chunk.policy_layer,  # NEW
                    'chunk_type': chunk.metadata.get('chunk_type', 'general'),
                    'has_statutes': len(chunk.metadata.get('legal_entities', {}).get('statutes', [])) > 0,
                    'has_cases': len(chunk.metadata.get('legal_entities', {}).get('case_citations', [])) > 0,
                    'has_monetary': len(chunk.metadata.get('legal_entities', {}).get('monetary_amounts', [])) > 0,
                    'content_preview': chunk.content[:200] + "..." if len(chunk.content) > 200 else chunk.content
                }
                metadata_rows.append(row)
            
            self.chunk_metadata = pd.DataFrame(metadata_rows)
            logger.info(f"Created metadata for {len(metadata_rows)} chunks")
            
        except Exception as e:
            logger.error(f"Error creating metadata dataframe: {str(e)}")
            raise
        
        return self
    
    def save_vector_database(self) -> 'FAISSBuilder':
        """Save complete vector database to disk"""
        try:
            logger.info("Saving vector database...")
            
            # Save FAISS index
            if self.faiss_index is not None:
                index_path = os.path.join(self.output_dir, "index", "faiss_index.index")
                faiss.write_index(self.faiss_index, index_path)
                logger.debug(f"Saved FAISS index to {index_path}")
            
            # Save embeddings
            if self.embeddings is not None:
                embeddings_path = os.path.join(self.output_dir, "index", "embeddings.npy")
                np.save(embeddings_path, self.embeddings)
                logger.debug(f"Saved embeddings to {embeddings_path}")
            
            # Save chunks metadata
            chunks_data = {
                'chunks': [chunk.to_dict() for chunk in self.chunks],
                # 'metadata': {
                    # 'total_chunks': len(self.chunks),
                    # 'embedding_dimension': self.embedding_dim,
                    # 'model_name': self.embedding_model_name,
                    # 'chunk_size': self.chunk_size,
                    # 'overlap': self.overlap,
                    
                # }
                'created_at': datetime.datetime.now().isoformat(),
            }
            
            chunks_path = os.path.join(self.output_dir, "metadata", "chunks.json")
            with open(chunks_path, 'w', encoding='utf-8') as f:
                json.dump(chunks_data, f, indent=2, ensure_ascii=False)
            logger.debug(f"Saved chunks to {chunks_path}")
            
            # Save metadata dataframe
            if not self.chunk_metadata.empty:
                metadata_path = os.path.join(self.output_dir, "metadata", "chunk_metadata.csv")
                self.chunk_metadata.to_csv(metadata_path, index=False)
                logger.debug(f"Saved metadata to {metadata_path}")
            
            # Save configuration
            config = {
                'embedding_model': self.embedding_model_name,
                'embedding_dimension': self.embedding_dim,
                'chunk_size': self.chunk_size,
                'overlap': self.overlap,
                'total_chunks': len(self.chunks),
                'index_type': type(self.faiss_index).__name__ if self.faiss_index else None,
                'created_at': datetime.datetime.now().isoformat()
            }
            
            config_path = os.path.join(self.output_dir, "config.json")
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(config, f, indent=2)
            
            logger.info(f"Vector database saved to {self.output_dir}")
            
        except Exception as e:
            logger.error(f"Error saving vector database: {str(e)}")
            raise
        
        return self
    
    def build_complete_database(self, index_type: str = "flat", batch_size: int = 32) -> 'FAISSBuilder':
        """Build complete vector database from preprocessed data"""
        try:
            logger.info("="*60)
            logger.info("Building complete vector database...")
            logger.info("="*60)
            
            start_time = datetime.datetime.now()
            
            (self
             .load_preprocessed_data()
             .generate_embeddings(batch_size=batch_size)
             .build_faiss_index(index_type=index_type)
             .create_metadata_dataframe()
             .save_vector_database())
            
            end_time = datetime.datetime.now()
            duration = (end_time - start_time).total_seconds()
            
            logger.info("="*60)
            logger.info("Vector Database Build Complete!")
            logger.info("="*60)
            logger.info(f"Total chunks: {len(self.chunks)}")
            logger.info(f"Embedding dimension: {self.embedding_dim}")
            logger.info(f"FAISS index size: {self.faiss_index.ntotal if self.faiss_index else 0}")
            logger.info(f"Build time: {duration:.2f} seconds ({duration/60:.2f} minutes)")
            logger.info(f"Output directory: {self.output_dir}")
            
            if not self.chunk_metadata.empty:
                type_counts = self.chunk_metadata['chunk_type'].value_counts()
                logger.info("\nChunk Type Distribution:")
                for chunk_type, count in type_counts.items():
                    logger.info(f"  {chunk_type}: {count}")
            
        except Exception as e:
            logger.error(f"Vector database build failed: {str(e)}")
            raise
        
        return self

if __name__ == "__main__":
    try:
        logger.info("="*60)
        logger.info("FAISS Vector Database Builder")
        logger.info("="*60)
        
        builder = FAISSBuilder(
            processed_data_dir="data/processed",
            output_dir="data/processed/_vectors",
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            chunk_size=512,
            overlap=64
        )
        
        builder.build_complete_database(
            index_type="flat",
            batch_size=32
        )
        
        logger.info("\nVector Database Build Successful!")
        
    except Exception as e:
        logger.error(f"\nVector Database Build Failed: {str(e)}")
        exit(1)