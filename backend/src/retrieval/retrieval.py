"""
Simple FAISS-based Retrieval System
Loads vector database and performs similarity search
"""

import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Tuple

# Setup logging
from src.utils.logger_config import logger


class SimpleRetriever:
    """
    Simple FAISS-based Vector Retrieval System with Hierarchical Policy Layers
    """
    
    def __init__(self, vector_db_path: str = "data/processed/_vectors"):
        """
        Initialize Simple Retriever
        
        Args:
            vector_db_path: Path to the vector database directory
        """
        try:
            self.vector_db_path = vector_db_path
            
            # Load configuration
            self.config = self._load_config()
            self.embedding_model_name = self.config['embedding_model']
            
            # Initialize embedding model
            logger.info(f"Loading embedding model: {self.embedding_model_name}")
            self.embedding_model = SentenceTransformer(self.embedding_model_name)
            
            # Load FAISS index and chunks data
            self.faiss_index = self._load_faiss_index()
            self.chunks_data = self._load_chunks_data()
            
            # Build layer indices for efficient filtering
            self._build_layer_indices()
            
            logger.info(f"Simple Retriever initialized successfully")
            logger.info(f"Index contains {self.faiss_index.ntotal} chunks")
            
        except Exception as e:
            logger.error(f"Error initializing Simple Retriever: {str(e)}")
            raise
    
    def _build_layer_indices(self):
        """Build indices for each policy layer for efficient filtering"""
        try:
            self.layer_indices = {
                'federal': [],
                'state': [],
                'company': []
            }
            
            for idx, chunk in enumerate(self.chunks_data):
                policy_layer = chunk.get('policy_layer', 'state')
                if policy_layer in self.layer_indices:
                    self.layer_indices[policy_layer].append(idx)
            
            logger.info(f"Layer distribution: "
                       f"Federal={len(self.layer_indices['federal'])}, "
                       f"State={len(self.layer_indices['state'])}, "
                       f"Company={len(self.layer_indices['company'])}")
            
        except Exception as e:
            logger.error(f"Error building layer indices: {str(e)}")
            # Fallback to empty indices
            self.layer_indices = {'federal': [], 'state': [], 'company': []}
    
    def _load_config(self) -> Dict:
        """Load vector database configuration"""
        config_path = os.path.join(self.vector_db_path, "config.json")
        with open(config_path, 'r') as f:
            config = json.load(f)
        return config
    
    def _load_faiss_index(self) -> faiss.Index:
        """Load FAISS index from disk"""
        index_path = os.path.join(self.vector_db_path, "index", "faiss_index.index")
        index = faiss.read_index(index_path)
        logger.info(f"Loaded FAISS index with {index.ntotal} vectors")
        return index
    
    def _load_chunks_data(self) -> List[Dict]:
        """Load chunks JSON data"""
        chunks_path = os.path.join(self.vector_db_path, "metadata", "chunks.json")
        with open(chunks_path, 'r',encoding = "utf-8") as f:
            data = json.load(f)
        
        chunks = data['chunks']
        logger.info(f"Loaded {len(chunks)} chunks")
        return chunks
    
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Search for most similar chunks
        
        Args:
            query: Input query text
            top_k: Number of top results to return
            
        Returns:
            List of top-k chunk dictionaries
        """
        try:
            logger.info(f"Searching for: '{query[:50]}...'")
            
            # Encode query to embedding
            query_embedding = self.embedding_model.encode([query])
            query_embedding = query_embedding.astype('float32')
            
            # Perform FAISS search
            scores, indices = self.faiss_index.search(query_embedding, top_k)
            
            # Get top-k chunks
            results = []
            for i in range(top_k):
                if indices[0][i] != -1:  # Valid index
                    chunk_idx = indices[0][i]
                    chunk = self.chunks_data[chunk_idx].copy()
                    chunk['similarity_score'] = float(scores[0][i])
                    results.append(chunk)
            
            logger.info(f"Found {len(results)} results")
            return results
            
        except Exception as e:
            logger.error(f"Error performing search: {str(e)}")
            raise
    
    def search_hierarchical(self, query: str, top_k_per_layer: int = 5) -> Dict[str, List[Dict]]:
        """
        Hierarchical search - get top-K from each policy layer
        
        Args:
            query: Input query text
            top_k_per_layer: Number of top results to return from each layer
            
        Returns:
            Dictionary with results for each layer: {'federal': [...], 'state': [...], 'company': [...]}
        """
        try:
            logger.info(f"Hierarchical search for: '{query[:50]}...'")
            
            # Encode query to embedding
            query_embedding = self.embedding_model.encode([query])
            query_embedding = query_embedding.astype('float32')
            
            hierarchical_results = {
                'federal': [],
                'state': [],
                'company': []
            }
            
            # Search in each layer
            for layer in ['federal', 'state', 'company']:
                layer_indices = self.layer_indices[layer]
                
                if not layer_indices:
                    logger.warning(f"No chunks found for layer: {layer}")
                    continue
                
                # Search all vectors (can't restrict FAISS search to subset directly)
                # So we search large K and filter by layer
                search_k = min(len(self.chunks_data), top_k_per_layer * 50)  # Search more to get enough per layer
                scores, indices = self.faiss_index.search(query_embedding, search_k)
                
                # Filter results by layer
                layer_results = []
                layer_indices_set = set(layer_indices)
                
                for i in range(search_k):
                    if indices[0][i] == -1:
                        continue
                    
                    chunk_idx = indices[0][i]
                    if chunk_idx in layer_indices_set:
                        chunk = self.chunks_data[chunk_idx].copy()
                        chunk['similarity_score'] = float(scores[0][i])
                        layer_results.append(chunk)
                        
                        if len(layer_results) >= top_k_per_layer:
                            break
                
                hierarchical_results[layer] = layer_results
                logger.info(f"Layer '{layer}': {len(layer_results)} results")
            
            return hierarchical_results
            
        except Exception as e:
            logger.error(f"Error performing hierarchical search: {str(e)}")
            raise


# Convenience function
def create_retriever(vector_db_path: str = "data/processed/_vectors") -> SimpleRetriever:
    """Create and return a SimpleRetriever instance"""
    return SimpleRetriever(vector_db_path)