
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
        rules = """You are to classify the scenario below for potential policy violations.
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
                    "content": "This is an answer that each and every employer \nmust reach for their individual company after careful reflection and consideration. If an employer does allow its employees to carry weapons and handguns, that employer is opening itself up \nto all sorts of legal liability which didn\u2019t exist before carrying a concealed handgun was permissible (e.g., an \nemployer could be held liable if one of their employees shoots and injures or kills someone within the scope 373",
                    "source_file": "texas-guidebook-for-employers-2024",
                    "chunk_index": 3150,
                    "page_number": 386,
                    "similarity_score": 0.42317914962768555
                },
                    ... ( top 12 relevant rows with highest similarity score in the exact above format)
                ]
            }
            - Your response must reflect in label: with values only "Broken"|"Not Broken"|"Uncertain"
            - The explanation to your answer must be in "Explanation" field
            - Respond with the form:
            {
                "label": "Broken"|"Not Broken"|"Uncertain"
                "Explanation":... 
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