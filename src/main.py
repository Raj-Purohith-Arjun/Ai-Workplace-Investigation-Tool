"""
Main file for testing FAISS-based retrieval system
"""

import json
from src.retrieval.ranker import create_ranker
from src.model_script.llm_classifier import llm_predict_from_object

def main():
    """Simple test of retrieval system with workplace violation scenario"""
    
    # Initialize ranker
    print("Initializing retrieval system...")
    ranker = create_ranker()
    print("System ready!")
    
    # Sample workplace violation query
    query = "An employee brings a small pocket knife into the workplace."
#    query = "An employee reports to work visibly intoxicated after lunch."
    
    print(f"\nQuery: {query}")
    print("="*50)
    
    # Get top-5 results
    results = ranker.get_top_k(query, top_k=5)
    
    # Print results
    print(f"Found {len(results)} results:\n")
    
    for i, result in enumerate(results, 1):
        print(f"--- Result {i} ---")
        print(f"Score: {result['similarity_score']:.4f}")
        print(f"Source: {result['source_file']}")
        print(f"Page: {result['page_number']}")
        print(f"Content: {result['content'][:150]}...")
        print()
    
    # Save results to JSON in results/ folder
    import os
    os.makedirs("results", exist_ok=True)
    
    output_data = {
        "query": query,
        "top_k_results": results
    }
    with open("results/retrieval_results.json", "w") as f:
        json.dump(output_data, f, indent=2)
    print("Results saved to: results/retrieval_results.json")

    result = llm_predict_from_object(output_data, "results")
    print("Results from LLM saved to: results/retrieval_results_llm.json")


if __name__ == "__main__":
    main()
