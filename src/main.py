"""
Main file for testing FAISS-based retrieval system with Hierarchical Policy Layers and LLM Classification
"""

import json
import os
from src.retrieval.ranker import create_ranker
from src.model_script.llm_classifier import llm_predict_from_object

def main():
    """Test hierarchical retrieval system with workplace violation scenario"""
    
    # Initialize ranker
    print("Initializing retrieval system...")
    ranker = create_ranker()
    print("System ready!")
    
    # Sample workplace violation queries
    queries = [
        "An employee brings a small pocket knife into the workplace.",
        "An employee reports to work visibly intoxicated after lunch.",
        "A manager discriminates against an employee based on their gender."
    ]
    
    # Select first query for testing
    query = queries[0]
    
    print(f"\n{'='*70}")
    print(f"Query: {query}")
    print(f"{'='*70}\n")
    
    # Get hierarchical results - top K from each layer
    print("Performing hierarchical retrieval (top-5 from each policy layer)...")
    hierarchical_results = ranker.get_top_k_hierarchical(query, top_k_per_layer=5)
    
    # Print results by layer
    print("\n" + "="*70)
    print("HIERARCHICAL RESULTS BY POLICY LAYER")
    print("="*70 + "\n")
    
    for layer in ['federal', 'state', 'company']:
        results = hierarchical_results.get(layer, [])
        print(f"🔴 {layer.upper()} LAYER: {len(results)} results")
        print("-" * 70)
        
        for i, result in enumerate(results, 1):
            print(f"\n  Result {i}:")
            print(f"  • Similarity Score: {result['similarity_score']:.4f}")
            print(f"  • Source: {result['source_file']}")
            print(f"  • Page: {result['page_number']}")
            print(f"  • Policy Layer: {result.get('policy_layer', 'N/A')}")
            print(f"  • Content: {result['content'][:150]}...")
        
        print()
    
    # Print summary
    summary = hierarchical_results.get('summary', {})
    print("="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Total Results: {summary.get('total_results', 0)}")
    print(f"Federal Layer: {'✓' if summary.get('has_federal') else '✗'}")
    print(f"State Layer:   {'✓' if summary.get('has_state') else '✗'}")
    print(f"Company Layer: {'✓' if summary.get('has_company') else '✗'}")
    print()
    
    # Save results to JSON in results/ folder
    os.makedirs("results", exist_ok=True)
    
    output_data = {
        "query": query,
        "hierarchical_results": hierarchical_results,
        "interpretation": {
            "hierarchy_principle": "Federal > State > Company",
            "note": "If ANY federal policy violation is found, it supersedes state and company policies"
        }
    }
    
    with open("results/hierarchical_retrieval_results.json", "w") as f:
        json.dump(output_data, f, indent=2)
    print(f"✓ Retrieval results saved to: results/hierarchical_retrieval_results.json")
    
    # Now run LLM classification with hierarchical results
    print("\n" + "="*70)
    print("Running LLM Classification with Hierarchical Policy Layers...")
    print("="*70 + "\n")
    
    try:
        llm_result = llm_predict_from_object(output_data, "results")
        
        print("="*70)
        print("LLM CLASSIFICATION RESULT")
        print("="*70)
        print(f"Label: {llm_result.get('label', 'N/A')}")
        print(f"\nExplanation:\n{llm_result.get('Explanation', 'N/A')}")
        print()
        print(f"✓ LLM results saved to: results/retrieval_results_llm.json")
        
    except Exception as e:
        print(f"⚠️ Error during LLM classification: {e}")
        print("(This may be due to missing API keys)")


if __name__ == "__main__":
    main()
