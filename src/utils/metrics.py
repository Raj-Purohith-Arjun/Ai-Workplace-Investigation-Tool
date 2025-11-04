# Metric Computation Utilities
"""
Evaluation script to compare base vs fine-tuned Saul-7B model
Tests on synthetic scenarios and computes metrics
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Tuple
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tqdm import tqdm
import logging

# Import your classifier (adjust path as needed)
from src.classifiers.llm_classifier import LLM_RAG_Classifier

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Evaluate and compare base vs fine-tuned models"""
    
    def __init__(
        self,
        test_data_path: str,
        base_model_name: str = "Equall/Saul-7B-Base",
        finetuned_model_path: str = None,
        output_dir: str = "./evaluation_results"
    ):
        self.test_data_path = test_data_path
        self.base_model_name = base_model_name
        self.finetuned_model_path = finetuned_model_path
        self.output_dir = output_dir
        
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
    def load_test_data(self) -> List[Dict]:
        """Load test scenarios"""
        logger.info(f"Loading test data from {self.test_data_path}")
        
        test_scenarios = []
        path = Path(self.test_data_path)
        
        if path.is_file():
            if path.suffix == '.jsonl':
                # JSONL format (from training data split)
                with open(path, 'r') as f:
                    for line in f:
                        test_scenarios.append(json.loads(line))
            else:
                # JSON format
                with open(path, 'r') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        test_scenarios.extend(data)
                    else:
                        test_scenarios.append(data)
        elif path.is_dir():
            # Load all JSON files
            for json_file in path.glob("*.json"):
                with open(json_file, 'r') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        test_scenarios.extend(data)
                    else:
                        test_scenarios.append(data)
        
        logger.info(f"Loaded {len(test_scenarios)} test scenarios")
        return test_scenarios
    
    def evaluate_model(
        self,
        test_data: List[Dict],
        use_finetuned: bool = False,
        model_path: str = None
    ) -> Tuple[List[str], List[str], List[Dict]]:
        """
        Evaluate a model on test data
        
        Returns:
            (true_labels, predicted_labels, detailed_results)
        """
        model_type = "fine-tuned" if use_finetuned else "base"
        logger.info(f"Evaluating {model_type} model...")
        
        true_labels = []
        predicted_labels = []
        detailed_results = []
        
        for idx, scenario in enumerate(tqdm(test_data, desc=f"Testing {model_type} model")):
            try:
                # Get ground truth label
                if 'label' in scenario:
                    # From synthetic data
                    true_label = scenario['label'].replace('_', ' ').title()  # "not_broken" -> "Not Broken"
                else:
                    # From JSONL training data (already has label extracted)
                    # Extract from text or skip
                    logger.warning(f"Skipping scenario {idx}: No ground truth label found")
                    continue
                
                # Prepare input context
                if 'query' in scenario and 'top_k_results' in scenario:
                    # Already has RAG context
                    context = scenario
                else:
                    # Need to generate RAG context (you'll need to integrate your retrieval here)
                    logger.warning(f"Scenario {idx} missing RAG context, skipping")
                    continue
                
                # Create classifier and predict
                classifier = LLM_RAG_Classifier(
                    context=context,
                    output_path=None,  # Don't save intermediate results
                    use_finetuned=use_finetuned,
                    finetuned_model_path=model_path
                )
                
                result = classifier.predict()
                pred_label = result['label']
                
                # Store results
                true_labels.append(true_label)
                predicted_labels.append(pred_label)
                
                detailed_results.append({
                    'scenario_id': scenario.get('id', f'scenario_{idx}'),
                    'query': scenario.get('query', scenario.get('scenario_text', '')),
                    'true_label': true_label,
                    'predicted_label': pred_label,
                    'explanation': result['Explanation'],
                    'correct': true_label == pred_label
                })
                
            except Exception as e:
                logger.error(f"Error processing scenario {idx}: {e}")
                continue
        
        return true_labels, predicted_labels, detailed_results
    
    def compute_metrics(
        self,
        true_labels: List[str],
        predicted_labels: List[str],
        model_name: str
    ) -> Dict:
        """Compute classification metrics"""
        
        accuracy = accuracy_score(true_labels, predicted_labels)
        report = classification_report(
            true_labels,
            predicted_labels,
            output_dict=True,
            zero_division=0
        )
        conf_matrix = confusion_matrix(
            true_labels,
            predicted_labels,
            labels=["Broken", "Not Broken", "Uncertain"]
        )
        
        logger.info(f"\n{'='*50}")
        logger.info(f"{model_name} Model Results")
        logger.info(f"{'='*50}")
        logger.info(f"Accuracy: {accuracy:.3f}")
        logger.info(f"\n{classification_report(true_labels, predicted_labels, zero_division=0)}")
        logger.info(f"\nConfusion Matrix:")
        logger.info(f"{conf_matrix}")
        
        return {
            'model_name': model_name,
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': conf_matrix.tolist()
        }
    
    def save_results(
        self,
        base_metrics: Dict,
        finetuned_metrics: Dict,
        base_detailed: List[Dict],
        finetuned_detailed: List[Dict]
    ):
        """Save evaluation results to files"""
        
        # Save metrics comparison
        comparison = {
            'base_model': base_metrics,
            'finetuned_model': finetuned_metrics,
            'improvement': {
                'accuracy': finetuned_metrics['accuracy'] - base_metrics['accuracy']
            }
        }
        
        metrics_path = os.path.join(self.output_dir, "metrics_comparison.json")
        with open(metrics_path, 'w') as f:
            json.dump(comparison, f, indent=2)
        
        logger.info(f"Saved metrics comparison to {metrics_path}")
        
        # Save detailed results
        base_df = pd.DataFrame(base_detailed)
        finetuned_df = pd.DataFrame(finetuned_detailed)
        
        base_csv = os.path.join(self.output_dir, "base_model_predictions.csv")
        finetuned_csv = os.path.join(self.output_dir, "finetuned_model_predictions.csv")
        
        base_df.to_csv(base_csv, index=False)
        finetuned_df.to_csv(finetuned_csv, index=False)
        
        logger.info(f"Saved detailed predictions to {self.output_dir}")
        
        # Create summary report
        summary = f"""
        ========================================
        MODEL EVALUATION SUMMARY
        ========================================
        
        Base Model: {self.base_model_name}
        Fine-tuned Model: {self.finetuned_model_path}
        
        Test Scenarios: {len(base_detailed)}
        
        BASE MODEL PERFORMANCE:
        - Accuracy: {base_metrics['accuracy']:.3f}
        - Correct Predictions: {sum(1 for r in base_detailed if r['correct'])}/{len(base_detailed)}
        
        FINE-TUNED MODEL PERFORMANCE:
        - Accuracy: {finetuned_metrics['accuracy']:.3f}
        - Correct Predictions: {sum(1 for r in finetuned_detailed if r['correct'])}/{len(finetuned_detailed)}
        
        IMPROVEMENT:
        - Accuracy Gain: {comparison['improvement']['accuracy']:.3f} ({comparison['improvement']['accuracy']*100:.1f}%)
        
        ========================================
        """
        
        summary_path = os.path.join(self.output_dir, "evaluation_summary.txt")
        with open(summary_path, 'w') as f:
            f.write(summary)
        
        logger.info(summary)
    
    def run_comparison(self):
        """Run full comparison between base and fine-tuned models"""
        
        # Load test data
        test_data = self.load_test_data()
        
        if len(test_data) == 0:
            logger.error("No test data found!")
            return
        
        # Evaluate base model
        logger.info("\n" + "="*50)
        logger.info("EVALUATING BASE MODEL")
        logger.info("="*50)
        base_true, base_pred, base_detailed = self.evaluate_model(
            test_data,
            use_finetuned=False
        )
        base_metrics = self.compute_metrics(base_true, base_pred, "Base")
        
        # Evaluate fine-tuned model
        if self.finetuned_model_path:
            logger.info("\n" + "="*50)
            logger.info("EVALUATING FINE-TUNED MODEL")
            logger.info("="*50)
            ft_true, ft_pred, ft_detailed = self.evaluate_model(
                test_data,
                use_finetuned=True,
                model_path=self.finetuned_model_path
            )
            ft_metrics = self.compute_metrics(ft_true, ft_pred, "Fine-tuned")
            
            # Save comparison results
            self.save_results(base_metrics, ft_metrics, base_detailed, ft_detailed)
        else:
            logger.warning("No fine-tuned model path provided, skipping comparison")
            
            # Save base model results only
            base_df = pd.DataFrame(base_detailed)
            base_csv = os.path.join(self.output_dir, "base_model_predictions.csv")
            base_df.to_csv(base_csv, index=False)
            
            metrics_path = os.path.join(self.output_dir, "base_model_metrics.json")
            with open(metrics_path, 'w') as f:
                json.dump(base_metrics, f, indent=2)


def main():
    """Run evaluation"""
    
    # Configuration
    TEST_DATA_PATH = "./finetuned_models/saul-7b-lora/training_data/test.jsonl"
    FINETUNED_MODEL_PATH = "./finetuned_models/saul-7b-lora/final_model" 
    OUTPUT_DIR = "./evaluation_results"
    
    # Initialize evaluator
    evaluator = ModelEvaluator(
        test_data_path=TEST_DATA_PATH,
        finetuned_model_path=FINETUNED_MODEL_PATH,
        output_dir=OUTPUT_DIR
    )
    
    # Run comparison
    evaluator.run_comparison()


if __name__ == "__main__":
    main()