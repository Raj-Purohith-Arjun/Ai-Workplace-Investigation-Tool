
import json
import os
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from src.utils.logger_config import logger
from openai import OpenAI
from transformers import Pipeline
from datetime import datetime
from dotenv import load_dotenv
load_dotenv()

class LLM_RAG_Classifier:
    """Simple LLM classifier for violation detection using RAG"""

    def __init__(self, context, output_path: str):
        self.output_path = output_path
        if isinstance(context, str):
            self.context = self.load_context(context)
        else:
            self.context = context
        self.model_init()

    def model_init(self):
        # Initialize API clients
        if os.environ.get("OPENAI_API_KEY"):
            self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
            self.MODEL = "gpt-4o"
            logger.info("Using OpenAI GPT API")
        elif os.environ.get("XAI_API_KEY"):
            GROK_API_KEY = os.environ.get("XAI_API_KEY")
            self.client = OpenAI(api_key=GROK_API_KEY, base_url="https://api.x.ai/v1")
            self.MODEL = "grok-4-fast"
            logger.info("Using Grok API")
        else:
            raise ValueError("API_CHOICE must be 'gpt' or 'grok'")

    def load_context(self, context_path:str) -> str:
        """
        Load raw scenarios from JSON
        """
        logger.info(f"Loading raw scenarios from {context_path}")
        with open(context_path) as json_file:
            json_data = json_file.read()
        return json_data

    def evaluate(self, X_test, y_test) -> dict:
        """
        Evaluate classifier performance
        """
        logger.info("Evaluating classifier...")

        # Predict
        y_pred = self.classifier.predict(X_test)
        y_pred_proba = self.classifier.predict_proba(X_test)

        # Calculate metrics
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
        rules = """You are a workplace policy violation classifier that analyzes scenarios against THREE HIERARCHICAL POLICY LAYERS.

POLICY HIERARCHY (CRITICAL - MUST FOLLOW):
1. FEDERAL (highest priority) - If ANY federal law/policy is violated → VIOLATION, regardless of state or company policies
2. STATE - State laws apply when no federal violation exists
3. COMPANY - Company policies are the least binding

HIERARCHY RULE: A federal violation ALWAYS supersedes state and company policies.

INPUT FORMAT:
The input contains a query (scenario) and hierarchical retrieval results from three policy layers:
{
    "query": "Scenario description here",
    "hierarchical_results": {
        "federal": [
            {"content": "policy text", "source_file": "document name", "page_number": X, "similarity_score": Y, "policy_layer": "federal"}
        ],
        "state": [...similar structure...],
        "company": [...similar structure...],
        "summary": {"total_results": N, "has_federal": bool, "has_state": bool, "has_company": bool}
    }
}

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

RESPONSE FORMAT (JSON only):
{
    "label": "Broken"|"Not Broken"|"Uncertain",
    "Explanation": "Your natural explanation referencing which policy layer sources you used and why..."
}
        """

        SYSTEM_PROMPT = rules
        # Convert context to JSON string if it's a dictionary
        if isinstance(self.context, dict):
            QUERY = json.dumps(self.context, indent=2)
        else:
            QUERY = self.context
        response = self.client.chat.completions.create(
            model=self.MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": QUERY}
            ],
            temperature=0.2  # Lower for determinism
            # Remove response_format if not supported
        )
        logger.info("System prompt: " + SYSTEM_PROMPT)
        logger.info("User prompt: " + QUERY)
        
        # Handle both string and dict contexts for logging
        if isinstance(self.context, dict):
            query_for_log = self.context
        else:
            query_for_log = json.loads(QUERY)
        input_dict = {"System": SYSTEM_PROMPT, "Query": query_for_log}
        
        content = response.choices[0].message.content
        logger.info("Received response")
        logger.info(f"Response content: {content}")
        
        # Strip markdown code blocks if present
        if content and content.strip().startswith('```'):
            # Find the actual JSON content between code blocks
            lines = content.strip().split('\n')
            if lines[0].startswith('```'):
                # Remove first line (```json or ```)
                lines = lines[1:]
            if lines and lines[-1].strip() == '```':
                # Remove last line (```)
                lines = lines[:-1]
            content = '\n'.join(lines)
            logger.info(f"Cleaned content after removing markdown: {content}")
        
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

    def save_results(self,result:dict, input_dict: dict) -> None:
        """Save results to a JSON file"""
        # Current datetime
        now = datetime.now()
        filename = "retrieval_results_llm.json"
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
            json.dump(json_context, f, indent=2, ensure_ascii=False)
        filename = "retrieval_input_llm.json"
        filepath = os.path.join(self.output_path, filename)
        with open(filepath, 'w') as f:
            json.dump(input_dict, f, indent=2, ensure_ascii=False)

def llm_predict_from_file(input_path):
    context_path = os.path.join(input_path, "retrieval_results.json")
    result_path = input_path
    classifier = LLM_RAG_Classifier(context_path, result_path)
    result = classifier.predict()
    return result

def llm_predict_from_object(json_object, result_path = None):
    if result_path is None:
        result_path = "results"  # default path
    classifier = LLM_RAG_Classifier(json_object, result_path)
    result = classifier.predict()
    return result

if __name__ == "__main__":
    # Get the project root directory
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(current_dir))
    result_path = os.path.join(project_root, "results")
    
    result = llm_predict_from_file(result_path)
    print(result["label"])
    print(result["Explanation"])