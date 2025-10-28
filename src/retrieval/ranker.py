"""
Simple Ranker Component with Hierarchical Policy Layer Business Logic
Just returns the top-K results from retrieval with hierarchical preference
"""

from typing import List, Dict
from src.utils.logger_config import logger
from src.retrieval.retrieval import SimpleRetriever


class SimpleRanker:
    """
    Simple Ranker - returns top-K results with hierarchical policy layer support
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
        Get top-K most similar chunks for a query (non-hierarchical)
        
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
    
    def get_top_k_hierarchical(self, query: str, top_k_per_layer: int = 5) -> Dict[str, List[Dict]]:
        """
        Get top-K results from each policy layer hierarchically
        
        Hierarchical precedence: Federal > State > Company
        If a federal violation is found, it takes precedence regardless of state or company policies.
        
        Args:
            query: Input query text
            top_k_per_layer: Number of top results to return from each layer
            
        Returns:
            Dictionary with results grouped by Prepolicy layer:
            {
                'federal': [...], 
                'state': [...], 
                'company': [...],
                'summary': {
                    'total_results': int,
                    'has_federal': bool,
                    'has_state': bool,
                    'has_company': bool
                }
            }
        """
        try:
            logger.info(f"Getting hierarchical top-{top_k_per_layer} results for query: '{query[:50]}...'")
            
            # Perform hierarchical search
            hierarchical_results = self.retriever.search_hierarchical(query, top_k_per_layer)
            
            # Add summary statistics
            hierarchical_results['summary'] = {
                'total_results': sum(len(results) for results in hierarchical_results.values() if isinstance(results, list)),
                'has_federal': len(hierarchical_results.get('federal', [])) > 0,
                'has_state': len(hierarchical_results.get('state', [])) > 0,
                'has_company': len(hierarchical_results.get('company', [])) > 0
            }
            
            logger.info(f"Hierarchical results: Federal={len(hierarchical_results['federal'])}, "
                       f"State={len(hierarchical_results['state'])}, "
                       f"Company={len(hierarchical_results['company'])}")
            
            return hierarchical_results
            
        except Exception as e:
            logger.error(f"Error getting hierarchical top-k results: {str(e)}")
            raise


# Convenience function
def create_ranker(vector_db_path: str = "data/processed/_vectors") -> SimpleRanker:
    """Create and return a SimpleRanker instance"""
    from src.retrieval.retrieval import create_retriever
    retriever = create_retriever(vector_db_path)
    return SimpleRanker(retriever)