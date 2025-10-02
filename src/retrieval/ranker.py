"""
Simple Ranker Component
Just returns the top-K results from retrieval
"""

from typing import List, Dict
from src.utils.logger_config import logger
from src.retrieval.retrieval import SimpleRetriever


class SimpleRanker:
    """
    Simple Ranker - just returns top-K results
    """
    
    def __init__(self, retriever: SimpleRetriever):
        """
        Initialize Simple Ranker
        
        Args:
            retriever: SimpleRetriever instance
        """
        self.retriever = retriever
        logger.info("Simple Ranker initialized")
    
    def get_top_k(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Get top-K most similar chunks for a query
        
        Args:
            query: Input query text
            top_k: Number of top results to return
            
        Returns:
            List of top-k chunk dictionaries with similarity scores
        """
        try:
            logger.info(f"Getting top-{top_k} results for query: '{query[:50]}...'")
            
            # Search for results
            results = self.retriever.search(query, top_k)
            
            logger.info(f"Returning {len(results)} top results")
            return results
            
        except Exception as e:
            logger.error(f"Error getting top-k results: {str(e)}")
            raise


# Convenience function
def create_ranker(vector_db_path: str = "data/processed/_vectors") -> SimpleRanker:
    """Create and return a SimpleRanker instance"""
    from src.retrieval.retrieval import create_retriever
    retriever = create_retriever(vector_db_path)
    return SimpleRanker(retriever)