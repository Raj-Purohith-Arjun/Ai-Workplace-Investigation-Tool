"""
Fine-tuning pipeline for Saul-7B model using LoRA
Handles data preparation, training, and evaluation
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Tuple
from datetime import datetime
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from sklearn.model_selection import train_test_split
# Setup logging
from src.utils.logger_config import logger

class SaulFineTuner:
    """Fine-tune Saul-7B model using LoRA on RAG-enhanced scenarios"""
    
    def __init__(
        self,
        model_name: str = "Equall/Saul-7B-Base",
        output_dir: str = "./models/finetuned_models/saul-7b-lora",
        synthetic_data_json: str = "./data/synthetic/combined_synthetic_data.json",
        test_split: float = 0.2
    ):
        self.model_name = model_name
        self.output_dir = output_dir
        self.synthetic_data_json = synthetic_data_json
        self.test_split = test_split
        
        # Create output directories
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        Path(f"{output_dir}/training_data").mkdir(exist_ok=True)
        
    def load_synthetic_scenarios(self) -> List[Dict]:
        """Load synthetic scenarios from JSON file(s)"""
        logger.info(f"Loading synthetic scenarios from {self.synthetic_data_json}")
        
        scenarios = []
        
        # Handle single file or directory
        path = Path(self.synthetic_data_json)
        try:
            with open(path, 'r') as f:
                data = json.load(f)
                # Handle both list and single object
                if isinstance(data, list):
                    scenarios.extend(data)
                else:
                    scenarios.append(data)
        except FileNotFoundError:    
            raise ValueError(f"Path {self.synthetic_data_json} not found")
        
        logger.info(f"Loaded {len(scenarios)} synthetic scenarios")
        return scenarios
    
    def generate_rag_context_for_scenario(self, scenario: Dict) -> Dict:
        """
        Generate RAG context *from* a synthetic scenario,
        using its 'citations' as the context.
        """
        logger.debug(f"Generating RAG context from scenario ID: {scenario.get('id', 'N/A')}")
        
        top_k_results = []
        if 'citations' in scenario:
            for i, citation in enumerate(scenario.get('citations', [])):
                top_k_results.append({
                    "chunk_id": f"citation_{i}", # Dummy chunk_id
                    "content": citation.get('text', ''),
                    "source_file": citation.get('info_source', 'Unknown'),
                    "page_number": citation.get('page_number', 0),
                    "similarity_score": 1.0
                })
        
        rag_context = {
            "query": scenario['scenario_text'],
            "top_k_results": top_k_results, # Use our transformed citations
            "label": scenario['label'].replace('_', ' ').title(),
            "Explanation": self._generate_explanation_from_scenario(scenario)
        }
        
        return rag_context
    
    def _generate_explanation_from_scenario(self, scenario: Dict) -> str:
        """Generate explanation from scenario evidence_needed and alleged_issue"""
        explanation_parts = []
        
        # Add main analysis
        if 'alleged_issue' in scenario and scenario['alleged_issue']:
            explanation_parts.append(
                f"This scenario involves a potential {scenario['alleged_issue']} issue."
            )
        
        # Add evidence needed
        if 'evidence_needed' in scenario and scenario['evidence_needed']:
            explanation_parts.append("\nEvidence to consider:")
            for evidence in scenario['evidence_needed']:
                explanation_parts.append(f"- {evidence}")
        
        # If no other parts, provide a default explanation
        if not explanation_parts:
            return "The label is based on the provided scenario and legal context."
            
        return "\n".join(explanation_parts)
    
    def prepare_training_data(self, scenarios: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        """
        Convert synthetic scenarios to training format and split train/test
        
        Returns: (train_data, test_data)
        """
        logger.info("Preparing training data...")
        
        # Generate RAG context for each scenario
        formatted_data = []
        for scenario in scenarios:
            if 'query' in scenario and 'top_k_results' in scenario:
                # Already has RAG context
                rag_context = scenario
            else:
                # Generate RAG context from the synthetic data
                rag_context = self.generate_rag_context_for_scenario(scenario)
            
            # Create training example
            training_example = self._format_for_training(rag_context)
            formatted_data.append(training_example)
        
        # Split into train/test
        train_data, test_data = train_test_split(
            formatted_data,
            test_size=self.test_split,
            random_state=42,
            # Stratify by label if the label key exists
            stratify=[d['label'] for d in formatted_data] if formatted_data else None
        )
        
        logger.info(f"Training examples: {len(train_data)}")
        logger.info(f"Test examples: {len(test_data)}")
        
        # Save splits
        self._save_data_split(train_data, test_data)
        
        return train_data, test_data
    
    def _format_for_training(self, rag_context: Dict) -> Dict:
        """Format RAG context into training prompt"""
        
        SYSTEM_PROMPT = """You are an expert workplace legal investigator. You need to classify the scenario below for potential policy violations.
- The input will contain the scenario in the query field 
- Analyze the provided 'context' only from the input under top_k_results field.
- Each context under the "top_k_results" field has keys like: chunk_id, content, source_file, page_number and similarity_score
- Do not make assumptions beyond the context.
- Your response MUST have "label" with values only "Broken"|"Not Broken"|"Uncertain"
- The explanation to your answer must be in "Explanation" field
- Respond in JSON format:
{
    "label": "Broken"|"Not Broken"|"Uncertain",
    "Explanation": "..."
}"""

        # Create user query (RAG context)
        user_query = json.dumps({
            "query": rag_context['query'],
            "top_k_results": rag_context.get('top_k_results', [])
        }, indent=2)
        
        # Create assistant response (ground truth)
        assistant_response = json.dumps({
            "label": rag_context['label'],
            "Explanation": rag_context['Explanation']
        }, indent=2)
        
        # Full training text
        full_text = f"{SYSTEM_PROMPT}\n\n{user_query}\n\nResponse:\n{assistant_response}"
        
        return {
            "text": full_text,
            "label": rag_context['label'] # For stratification
        }
    
    def _save_data_split(self, train_data: List[Dict], test_data: List[Dict]):
        """Save train/test splits to disk"""
        train_path = f"{self.output_dir}/training_data/train.jsonl"
        test_path = f"{self.output_dir}/training_data/test.jsonl"
        
        with open(train_path, 'w') as f:
            for item in train_data:
                f.write(json.dumps(item) + '\n')
        
        with open(test_path, 'w') as f:
            for item in test_data:
                f.write(json.dumps(item) + '\n')
        
        logger.info(f"Saved training data to {train_path}")
        logger.info(f"Saved test data to {test_path}")
    
    def setup_model_and_tokenizer(self):
        """Load Saul-7B model and tokenizer with LoRA configuration"""
        logger.info(f"Loading model: {self.model_name}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True
        )
        
        # Add padding token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        # Load model in 8-bit for memory efficiency
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            load_in_8bit=True,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16
        )
        
        # Prepare model for k-bit training
        self.model = prepare_model_for_kbit_training(self.model)
        
        # LoRA configuration
        lora_config = LoraConfig(
            r=16,  # Rank of LoRA matrices
            lora_alpha=32,  # Scaling factor
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )
        
        # Apply LoRA
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()
        
        logger.info("Model setup complete with LoRA")
    
    def create_dataset(self, data: List[Dict]) -> Dataset:
        """Convert data to HuggingFace Dataset format"""
        
        def tokenize_function(examples):
            return self.tokenizer(
                examples["text"],
                truncation=True,
                max_length=2048,
                padding="max_length"
            )
        
        # Create dataset
        dataset = Dataset.from_dict({"text": [d["text"] for d in data]})
        
        # Tokenize
        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=dataset.column_names
        )
        
        return tokenized_dataset
    
    def train(
        self,
        train_data: List[Dict],
        eval_data: List[Dict],
        num_epochs: int = 3,
        batch_size: int = 4,
        learning_rate: float = 2e-4,
        warmup_steps: int = 100,
        logging_steps: int = 10,
        save_steps: int = 100
    ):
        """Fine-tune the model using LoRA"""
        logger.info("Starting training...")
        
        # Create datasets
        train_dataset = self.create_dataset(train_data)
        eval_dataset = self.create_dataset(eval_data)
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=self.output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            gradient_accumulation_steps=4,
            learning_rate=learning_rate,
            warmup_steps=warmup_steps,
            logging_steps=logging_steps,
            save_steps=save_steps,
            evaluation_strategy="steps",
            eval_steps=save_steps,
            save_total_limit=3,
            load_best_model_at_end=True,
            fp16=True,  # Mixed precision training
            report_to="none",  # Disable wandb/tensorboard
            remove_unused_columns=False,
        )
        
        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False  # Causal LM, not masked LM
        )
        
        # Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
        )
        
        # Train
        trainer.train()
        
        # Save final model
        final_model_path = f"{self.output_dir}/final_model"
        trainer.save_model(final_model_path)
        self.tokenizer.save_pretrained(final_model_path)
        
        logger.info(f"Training complete! Model saved to {final_model_path}")
        
        return trainer
    
    def run_full_pipeline(self):
        """Execute the complete fine-tuning pipeline"""
        logger.info("=" * 50)
        logger.info("Starting Saul-7B Fine-Tuning Pipeline")
        logger.info("=" * 50)
        
        # Step 1: Load and prepare data
        scenarios = self.load_synthetic_scenarios()
        train_data, test_data = self.prepare_training_data(scenarios)
        
        # Step 2: Setup model
        self.setup_model_and_tokenizer()
        
        # Step 3: Train
        trainer = self.train(train_data, test_data)
        
        logger.info("=" * 50)
        logger.info("Fine-tuning pipeline complete!")
        logger.info(f"Model saved to: {self.output_dir}/final_model")
        logger.info("=" * 50)
        
        return trainer


def main():
    # Configuration
    synthetic_data_json = "./data/synthetic/combined_synthetic_data.json"
    OUTPUT_DIR = "./data/processed/saul-7b-lora"
    
    # Initialize fine-tuner
    finetuner = SaulFineTuner(
        model_name="Equall/Saul-7B-Base",
        output_dir=OUTPUT_DIR,
        synthetic_data_json=synthetic_data_json,
        test_split=0.2
    )
    
    # Run the pipeline
    finetuner.run_full_pipeline()


if __name__ == "__main__":
    main()