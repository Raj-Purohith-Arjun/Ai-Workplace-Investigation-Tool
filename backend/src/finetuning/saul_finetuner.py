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
try:
    from src.utils.logger_config import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO)
    logger.warning("Could not import custom logger. Using basic logging.")


class SaulFineTuner:
    """Fine-tune Saul-7B model using LoRA on RAG-enhanced scenarios"""
    
    def __init__(
        self,
        model_name: str = "/scratch/user/adarsh0801/HR/offline_models/Saul-7B-Base",
        output_dir: str = "/scratch/user/adarsh0801/HR/ai-workplace-investigation-tool/src/finetuning/saul-7b-lora",
        synthetic_data_json: str = "/scratch/user/adarsh0801/HR/ai-workplace-investigation-tool/data/synthetic/combined_synthetic_data.json",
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
        
        --- UPDATED for hierarchical results and cited_sources ---
        """
        logger.debug(f"Generating RAG context from scenario ID: {scenario.get('id', 'N/A')}")
        
        hierarchical_results = {
            "federal": [],
            "state": [],
            "company": []
        }
        
        cited_sources = []

        if 'citations' in scenario:
            for i, citation in enumerate(scenario.get('citations', [])):
                # Create a stable chunk_id for training
                chunk_id = f"syn_chunk_{scenario.get('id', 'N/A')}_{i}"
                policy_layer_raw = citation.get('level', 'state').lower()

                # Extract the key hierarchical word
                if "federal" in policy_layer_raw:
                    policy_layer = "federal"
                elif "state" in policy_layer_raw:
                    policy_layer = "state"
                elif "company" in policy_layer_raw:
                    policy_layer = "company"
                else:
                    policy_layer = "state" # Default if no match

                chunk_data = {
                    "chunk_id": chunk_id,
                    "content": citation.get('text', ''),
                    "source_file": citation.get('info_source', 'Unknown'),
                    "page_number": citation.get('page_number', 0),
                    "similarity_score": 1.0,  # Dummy score
                    "policy_layer": policy_layer
                }
                
                hierarchical_results[policy_layer].append(chunk_data)
                
                # We assume all provided citations in synthetic data are relevant
                cited_sources.append({
                    "chunk_id": chunk_id,
                    "reason": "This source provides the primary evidence for the classification."
                })
        
        rag_context = {
            "query": scenario['scenario_text'],
            "hierarchical_results": hierarchical_results, # Use new hierarchical struct
            "label": scenario['label'].replace('_', ' ').title(),
            "Explanation": self._generate_explanation_from_scenario(scenario),
            "cited_sources": cited_sources # Add new ground truth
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
            # --- MODIFIED: Check for new key ---
            if 'query' in scenario and 'hierarchical_results' in scenario:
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
        
        # --- NEW SYSTEM PROMPT (from llm_classifier.py) ---
        SYSTEM_PROMPT = """You are a workplace policy violation classifier that analyzes scenarios against THREE HIERARCHICAL POLICY LAYERS.

POLICY HIERARCHY (CRITICAL - MUST FOLLOW):
1. FEDERAL (highest priority) - If ANY federal law/policy is violated → VIOLATION, regardless of state or company policies
2. STATE - State laws apply when no federal violation exists
3. COMPANY - Company policies are the least binding

HIERARCHY RULE: A federal violation ALWAYS supersedes state and company policies.

INPUT FORMAT:
The input contains a query (scenario) and hierarchical retrieval results from three policy layers. Each result includes a unique chunk_id that you MUST use when citing:
{
    "query": "Scenario description here",
    "hierarchical_results": {
        "federal": [
            {"chunk_id": "chunk_abc123", "content": "policy text", "source_file": "document name", "page_number": X, "similarity_score": Y, "policy_layer": "federal"}
        ],
        "state": [...similar structure with chunk_id...],
        "company": [...similar structure with chunk_id...],
        "summary": {"total_results": N, "has_federal": bool, "has_state": bool, "has_company": bool}
    }
}

IMPORTANT: Each chunk has a unique "chunk_id" field. When you cite a source, you MUST return the exact "chunk_id" from that chunk.

ANALYSIS RULES:
1. Examine results from ALL three layers (federal, state, company)
2. Check FEDERAL first - if violation exists there, classify as "Broken"
3. If no federal violation, check STATE layer
4. If no state violation, check COMPANY layer
5. If all layers allow the behavior (no violation found), classify as "Not Broken"
6. If evidence is conflicting or insufficient or is unclear, classify as "Uncertain"
7. Use ONLY the provided context - do not make assumptions

EXPLANATION REQUIREMENTS:
- Must naturally mention which policy layer(s) informed your decision
- Reference the source(s) you used (e.g., "Based on federal sources...", "State and company policies indicate...")
- If a layer has no relevant content, mention it naturally (e.g., "Federal sources do not address this directly, but state and company policies state...")
- Be conversational and clear about your reasoning

CITATION REQUIREMENTS (CRITICAL):
- You MUST cite ONLY the specific chunks that directly contributed to your classification decision
- When citing a chunk, you MUST return the exact "chunk_id" from that chunk (e.g., "chunk_6d1efe32260cc265")
- PRIORITIZE THE MOST SPECIFIC AND RELEVANT SOURCES:
  * If multiple sources from the same layer exist, ALWAYS choose the one MOST SPECIFICALLY related to the query topic
  * Look for section titles, headers, or content that DIRECTLY addresses the query keywords.
  * Prefer sources that explicitly mention keywords from the query over generic policy statements
- Include sources from EACH policy layer that you actually used in your reasoning
- Do NOT cite sources you reviewed but did not use in your decision
- In your explanation, reference the specific documents and if there is specific sections mentioned that or the content(text) that you used to make your decision.

RESPONSE FORMAT (JSON only):
{
    "label": "Broken"|"Not Broken"|"Uncertain",
    "Explanation": "Your natural explanation referencing which specific policy sources you used and why...",
    "cited_sources": [
        {
            "chunk_id": "REQUIRED - exact chunk_id from the input chunk you used (e.g., chunk_6d1efe32260cc265)",
            "reason": "Brief reason why this source was important"
        }
    ]
}

CRITICAL: Only return chunk_id and reason. We will automatically get all other information (source_file, page_number, policy_layer, content) from the chunk_id.
"""

        # --- MODIFIED: Create user query (RAG context) ---
        user_query = json.dumps({
            "query": rag_context['query'],
            "hierarchical_results": rag_context.get('hierarchical_results', {})
        }, indent=2)
        
        # --- MODIFIED: Create assistant response (ground truth) ---
        assistant_response = json.dumps({
            "label": rag_context['label'],
            "Explanation": rag_context['Explanation'],
            "cited_sources": rag_context['cited_sources'] # Added new key
        }, indent=2)
        
        # Full training text
        # We need to construct the prompt in the way the model expects.
        # Based on Saul-7B, it's likely a chat-like format.
        # Let's use a standard System, User, Assistant format.
        
        # NOTE: This format might need to be adjusted to match
        # the exact chat template Saul-7B was trained on.
        # For now, we use a generic and clear format.
        
        # Using a format that mimics the API call in llm_classifier.py
        # <|system|>\n{SYSTEM_PROMPT}\n<|user|>\n{user_query}\n<|assistant|>\n{assistant_response}
        # Since this is a base model, a simpler prompt format might be better.
        # The original `saul_finetuner.py` used:
        # f"{SYSTEM_PROMPT}\n\n{user_query}\n\nResponse:\n{assistant_response}"
        # Let's stick to that for consistency.
        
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
                f.write(json.dumps({"text": item['text']}) + '\n') # Only save text
        
        with open(test_path, 'w') as f:
            for item in test_data:
                f.write(json.dumps({"text": item['text']}) + '\n') # Only save text
        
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
            logger.info("Setting pad_token to eos_token")
        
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
            # Updated target_modules might be needed if Saul-7B differs,
            # but this is a common default for Llama-based models.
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
            # Tokenize the text
            return self.tokenizer(
                examples["text"],
                truncation=True,
                max_length=4096, # Increased max_length for complex prompts
                padding="max_length",
                add_special_tokens=True # Ensure BOS/EOS tokens are added
            )
        
        # Create dataset from the 'text' field
        dataset = Dataset.from_dict({"text": [d["text"] for d in data]})
        
        # Tokenize
        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True,
            num_proc=4, # Use multiple processes for tokenization
            remove_columns=dataset.column_names
        )
        
        return tokenized_dataset
    
    def train(
        self,
        train_data: List[Dict],
        eval_data: List[Dict],
        num_epochs: int = 3,
        batch_size: int = 2, # Smaller batch size for larger context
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
            gradient_accumulation_steps=8, # Accumulate gradients
            learning_rate=learning_rate,
            warmup_steps=warmup_steps,
            logging_steps=logging_steps,
            save_steps=save_steps,
            evaluation_strategy="steps", # Changed from eval_strategy
            eval_steps=save_steps,
            save_total_limit=3,
            load_best_model_at_end=True,
            fp16=True,
            report_to="none",
            remove_unused_columns=False,
            
            # === CRITICAL FIXES FOR SINGLE GPU ===
            local_rank=-1,  # Disable distributed training
            ddp_find_unused_parameters=False,  # Not needed for single GPU
            dataloader_num_workers=2,
            dataloader_pin_memory=True,
            
            # === Gradient Checkpointing (can save memory) ===
            # Re-enabled, as it's very useful for large models.
            # The 'use_reentrant=False' is preferred with newer PyTorch versions.
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={'use_reentrant': False},
            
            # === ADDITIONAL STABILITY OPTIONS ===
            max_grad_norm=1.0,  # Gradient clipping
            logging_first_step=True,
            disable_tqdm=False,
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
        logger.info(f"Starting training with {len(train_dataset)} examples")
        total_steps = (len(train_dataset) // (batch_size * 8)) * num_epochs
        logger.info(f"Total steps: {total_steps}")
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
        logger.info("Starting Saul-7B Fine-Tuning Pipeline (Hierarchical)")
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
    print("=" * 60)
    print("CUDA Diagnostics:")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    print(f"CUDA Device Count: {torch.cuda.device_count()}")
    if torch.cuda.is_available():
        print(f"CUDA Device Name: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    print(f"PyTorch Version: {torch.__version__}")
    print("=" * 60)
    
    # Exit if CUDA is not available
    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available!")
        print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'NOT SET')}")
        print(f"LD_LIBRARY_PATH: {os.environ.get('LD_LIBRARY_PATH', 'NOT SET')}")
        raise RuntimeError("CUDA not available. Cannot proceed with GPU training.")
    
    # --- Environment setup for single-GPU HPRC node ---
    # These should be set to ensure transformers/accelerate don't
    # try to initialize a distributed environment.
    os.environ['WORLD_SIZE'] = '1'
    os.environ['RANK'] = '0'
    os.environ['LOCAL_RANK'] = '-1' # Tell transformers not to use DDP
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '29500' # A default port
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'

    
    # Configuration
    # --- Use absolute paths from HPRC root ---
    # (Assuming /scratch/user/adarsh0801/HR is your project root on HPRC)
    PROJECT_ROOT_HPRC = "/scratch/user/adarsh0801/HR/ai-workplace-investigation-tool"
    
    synthetic_data_json = f"{PROJECT_ROOT_HPRC}/data/synthetic/combined_synthetic_data.json"
    OUTPUT_DIR = f"{PROJECT_ROOT_HPRC}/data/processed/saul-7b-lora"
    MODEL_PATH = "/scratch/user/adarsh0801/HR/offline_models/Saul-7B-Base"
    
    logger.info(f"Using model: {MODEL_PATH}")
    logger.info(f"Using data: {synthetic_data_json}")
    logger.info(f"Outputting to: {OUTPUT_DIR}")
    
    # Initialize fine-tuner
    finetuner = SaulFineTuner(
        model_name=MODEL_PATH,
        output_dir=OUTPUT_DIR,
        synthetic_data_json=synthetic_data_json,
        test_split=0.2
    )
    
    # Run the pipeline
    finetuner.run_full_pipeline()


if __name__ == "__main__":
    main()