import json
import os
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from src.utils.logger_config import logger
from openai import OpenAI
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from datetime import datetime
from dotenv import load_dotenv
load_dotenv()

class LLM_RAG_Classifier:
    """LLM classifier for violation detection using RAG with conversational support"""

    def __init__(self, context, output_path: str, use_finetuned: bool = False, finetuned_model_path: str = None):
        self.output_path = output_path
        self.MODEL = "Equall/Saul-7B-Base"
        self.use_finetuned = use_finetuned
        self.finetuned_model_path = finetuned_model_path
        
        if isinstance(context, str):
            self.context = self.load_context(context)
        else:
            self.context = context
        self.model_init()

    def model_init(self):
        """Initialize the model based on MODEL name"""
        if self.MODEL == "gpt-4o":
            self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
            logger.info("Using OpenAI GPT API")
        elif self.MODEL == "grok-4-fast":
            GROK_API_KEY = os.environ.get("XAI_API_KEY")
            self.client = OpenAI(api_key=GROK_API_KEY, base_url="https://api.x.ai/v1")
            logger.info("Using Grok API")
        else:
            self.client = None
            self.MODEL = "Equall/Saul-7B-Base"
            
            # Load fine-tuned model if specified
            if self.use_finetuned and self.finetuned_model_path:
                logger.info(f"Loading fine-tuned Saul-7B model from {self.finetuned_model_path}")
                self._load_finetuned_model()
            else:
                logger.info("Using base Equall/Saul-7B-Base model")
                self.pipe = None  # Will be initialized on first use

    def _load_finetuned_model(self):
        """Load fine-tuned LoRA model"""
        try:
            import torch
            
            # Load base model
            base_model = AutoModelForCausalLM.from_pretrained(
                self.MODEL,
                load_in_8bit=True,
                device_map="auto",
                trust_remote_code=True,
                torch_dtype=torch.float16
            )
            
            # Load LoRA adapters
            self.model = PeftModel.from_pretrained(
                base_model,
                self.finetuned_model_path,
                device_map="auto"
            )
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.finetuned_model_path,
                trust_remote_code=True
            )
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            logger.info("Fine-tuned model loaded successfully")
            self.pipe = None  # We'll use model directly
            
        except Exception as e:
            logger.error(f"Failed to load fine-tuned model: {e}")
            logger.info("Falling back to base model")
            self.use_finetuned = False
            self.pipe = None

    def load_context(self, context_path: str) -> str:
        """Load raw scenarios from JSON"""
        logger.info(f"Loading raw scenarios from {context_path}")
        with open(context_path) as json_file:
            json_data = json_file.read()
        return json_data

    def evaluate(self, X_test, y_test) -> dict:
        """Evaluate classifier performance"""
        logger.info("Evaluating classifier...")

        y_pred = self.classifier.predict(X_test)
        y_pred_proba = self.classifier.predict_proba(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        conf_matrix = confusion_matrix(y_test, y_pred)

        logger.info(f"Accuracy: {accuracy:.3f}")
        logger.info(f"\n{classification_report(y_test, y_pred)}")

        return {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': conf_matrix.tolist(),
            'predictions': y_pred.tolist(),
            'probabilities': y_pred_proba.tolist()
        }

    def predict(self) -> dict:
        """Main prediction method for new scenario analysis"""
        SYSTEM_PROMPT = """You are to classify the scenario below for potential policy violations.
            - The input will contain the scenario in the query field 
            - Analyze the provided 'context' only from the input under top_k_results field.
            - Each context under the "top_k_results" field keys like: chunk_id, content, source_file, page_number and similarity_score
            - Do not make assumptions beyond the context.
            - The input will be of the form :
            {
                "query": "An employee brings a small pocket knife into the workplace.",
                "top_k_results": [
                {
                    "chunk_id": "chunk_e93e972d5477d05e",
                    "content": "This is an answer that each and every employer \nmust reach for their individual company after careful reflection and consideration. If an employer does allow its employees to carry weapons and handguns, that employer is opening itself up \nto all sorts of legal liability which didn't exist before carrying a concealed handgun was permissible (e.g., an \nemployer could be held liable if one of their employees shoots and injures or kills someone within the scope 373",
                    "source_file": "texas-guidebook-for-employers-2024",
                    "chunk_index": 3150,
                    "page_number": 386,
                    "similarity_score": 0.42317914962768555
                },
                    ... ( top 12 relevant rows with highest similarity score in the exact above format)
                ]
            }
            - Your response MUST reflect in label: with values only "Broken"|"Not Broken"|"Uncertain"
            - The explanation to your answer must be in "Explanation" field
            - Respond with the form:
            {
                "label": "Broken"|"Not Broken"|"Uncertain"
                "Explanation":... 
            }
        """

        # Convert context to JSON string if it's a dictionary
        if isinstance(self.context, dict):
            QUERY = json.dumps(self.context, indent=2)
        else:
            QUERY = self.context
            
        if self.MODEL.startswith("gpt") or self.MODEL.startswith("grok"):
            response = self.client.chat.completions.create(
                model=self.MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": QUERY}
                ],
                temperature=0.1
            )
            content = response.choices[0].message.content
            
        elif self.MODEL.startswith("Equall"):
            # Use plain text format for Saul-7B (avoid chat template issues)
            full_prompt = f"{SYSTEM_PROMPT}\n\n{QUERY}\n\nResponse:"
            
            if self.use_finetuned and hasattr(self, 'model'):
                # Use fine-tuned model directly
                logger.info("Using fine-tuned model for prediction")
                inputs = self.tokenizer(
                    full_prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=2048
                ).to(self.model.device)
                
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=512,
                    temperature=0.2,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id
                )
                
                content = self.tokenizer.decode(
                    outputs[0][inputs['input_ids'].shape[1]:],
                    skip_special_tokens=True
                ).strip()
            else:
                # Use base model with pipeline
                logger.info("Using base model for prediction")
                if self.pipe is None:
                    self.pipe = pipeline(
                        "text-generation", 
                        model=self.MODEL, 
                        trust_remote_code=True,
                        device_map="auto"
                    )
                
                response = self.pipe(
                    full_prompt,
                    max_new_tokens=512,
                    temperature=0.2,
                    do_sample=True,
                    return_full_text=False
                )
                content = response[0]['generated_text'].strip()
        
        logger.info("User prompt: " + QUERY[:200] + "...")
        
        # Handle both string and dict contexts for logging
        if isinstance(self.context, dict):
            query_for_log = self.context
        else:
            query_for_log = json.loads(QUERY)
        input_dict = {"System": SYSTEM_PROMPT, "Query": query_for_log}
        
        logger.info("Received response")
        logger.info(f"Response content: {content[:200]}...")
        
        # Strip markdown code blocks if present
        if content and content.strip().startswith('```'):
            lines = content.strip().split('\n')
            if lines[0].startswith('```'):
                lines = lines[1:]
            if lines and lines[-1].strip() == '```':
                lines = lines[:-1]
            content = '\n'.join(lines)
            logger.info(f"Cleaned content after removing markdown")
        
        try:
            result = json.loads(content)
            if self.output_path is not None:
                self.save_results(result, input_dict)
        except json.JSONDecodeError:
            logger.error("JSON decode failed. Got content:\n%s", content)
            logger.error(f"Content type: {type(content)}")
            logger.error(f"Content length: {len(content) if content else 'None'}")
            raise
        return result

    def predict_followup(self, conversation_history: list, max_history_turns: int = 2) -> dict:
        """
        Handle follow-up questions with conversation context
        
        Args:
            conversation_history: List of previous messages [{"role": "user"/"assistant", "content": "..."}]
            max_history_turns: Maximum number of previous turns to keep (default: 2 = last 4 messages)
        
        Returns:
            dict with 'label' and 'Explanation'
        """
        SYSTEM_PROMPT = """You are a legal compliance assistant helping managers understand workplace violations.

A manager has previously asked you to analyze a workplace scenario, and you provided an analysis.
Now they have a follow-up question about that SAME case.

Your task:
- Answer their follow-up question based on the original scenario and your previous analysis
- Reference the citations and evidence already provided when relevant
- If they provide new information (e.g., "what if they had permission?"), refine your analysis accordingly
- Maintain consistency with your previous assessment unless new info changes it
- If the question cannot be answered with available context, acknowledge this clearly

Response format (JSON):
{
    "label": "Broken"|"Not Broken"|"Uncertain",
    "Explanation": "Detailed answer to their follow-up question with relevant citations..."
}"""

        # Truncate conversation history to keep only recent turns (performance optimization)
        max_messages = max_history_turns * 2
        if len(conversation_history) > max_messages:
            truncated_history = conversation_history[-max_messages:]
            logger.info(f"Truncated conversation history from {len(conversation_history)} to {len(truncated_history)} messages")
        else:
            truncated_history = conversation_history
        
        logger.info(f"Follow-up query with {len(truncated_history)} messages in history")
        
        if self.MODEL.startswith("gpt") or self.MODEL.startswith("grok"):
            # Build messages for API
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            messages.extend(truncated_history)
            
            response = self.client.chat.completions.create(
                model=self.MODEL,
                messages=messages,
                temperature=0.2
            )
            content = response.choices[0].message.content
            
        elif self.MODEL.startswith("Equall"):
            # For Saul-7B, format as single prompt
            formatted_prompt = SYSTEM_PROMPT + "\n\n=== CONVERSATION HISTORY ===\n\n"
            
            for msg in truncated_history:
                role = "MANAGER" if msg["role"] == "user" else "ASSISTANT"
                formatted_prompt += f"{role}: {msg['content']}\n\n"
            
            formatted_prompt += "ASSISTANT:"
            
            if self.use_finetuned and hasattr(self, 'model'):
                # Use fine-tuned model
                inputs = self.tokenizer(
                    formatted_prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=2048
                ).to(self.model.device)
                
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=512,
                    temperature=0.2,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id
                )
                
                content = self.tokenizer.decode(
                    outputs[0][inputs['input_ids'].shape[1]:],
                    skip_special_tokens=True
                ).strip()
            else:
                # Use base model
                if self.pipe is None:
                    self.pipe = pipeline(
                        "text-generation", 
                        model=self.MODEL, 
                        trust_remote_code=True,
                        device_map="auto"
                    )
                
                response = self.pipe(
                    formatted_prompt,
                    max_new_tokens=512,
                    temperature=0.2,
                    do_sample=True,
                    return_full_text=False
                )
                content = response[0]['generated_text'].strip()
        
        logger.info(f"Follow-up response received: {content[:200]}...")
        
        # Parse response (strip markdown if present)
        if content and content.strip().startswith('```'):
            lines = content.strip().split('\n')
            if lines[0].startswith('```'):
                lines = lines[1:]
            if lines and lines[-1].strip() == '```':
                lines = lines[:-1]
            content = '\n'.join(lines)
        
        try:
            result = json.loads(content)
        except json.JSONDecodeError:
            logger.error("JSON decode failed for follow-up. Got content:\n%s", content)
            # Fallback: wrap raw text as explanation
            result = {
                "label": "Uncertain",
                "Explanation": content if content else "Unable to process follow-up question."
            }
        
        return result

    def save_results(self, result: dict, input_dict: dict) -> None:
        """Save results to a JSON file"""
        now = datetime.now()
        
        # Determine model type for filename
        model_suffix = "_finetuned" if self.use_finetuned else ""
        
        filename = f"retrieval_results_llm{model_suffix}.json"
        filepath = os.path.join(self.output_path, filename)
        logger.info(f"Saving results to {filepath}")
        
        with open(filepath, 'w') as f:
            # Handle both string and dict contexts
            if isinstance(self.context, str):
                json_context = json.loads(self.context)
            else:
                json_context = self.context.copy()
            
            json_context["label"] = result["label"]
            json_context["Explanation"] = result["Explanation"]
            json_context["timestamp"] = now.isoformat()
            json_context["model_type"] = "finetuned" if self.use_finetuned else "base"
            json.dump(json_context, f, indent=2, ensure_ascii=False)
        
        filename = f"retrieval_input_llm{model_suffix}.json"
        filepath = os.path.join(self.output_path, filename)
        with open(filepath, 'w') as f:
            json.dump(input_dict, f, indent=2, ensure_ascii=False)