import json
import os
import requests
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from src.utils.logger_config import logger
from openai import OpenAI
import google.generativeai as genai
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
        """Initialize LLM client based on available API keys"""
        if os.environ.get("OPENAI_API_KEY"):
            self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
            self.MODEL = "gpt-4o"
            self.api_type = "openai"
            logger.info("Using OpenAI GPT API")

        elif os.environ.get("XAI_API_KEY"):
            GROK_API_KEY = os.environ.get("XAI_API_KEY")
            self.client = OpenAI(api_key=GROK_API_KEY, base_url="https://api.x.ai/v1")
            self.MODEL = "grok-4-fast"
            self.api_type = "openai"  # Grok uses OpenAI-compatible API
            logger.info("Using Grok API")

        elif os.environ.get("GEMINI_API_KEY"):
            genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))
            # Use latest stable model - allow override via environment variable
            model_name = "gemini-flash-latest"
            self.client = genai.GenerativeModel(model_name)
            self.MODEL = model_name
            self.api_type = "gemini"
            logger.info(f"Using Google Gemini API with model: {model_name}")

        elif os.environ.get("HF_ENDPOINT_URL") and os.environ.get("HF_API_TOKEN"):
            logger.info(f"Using Hugging Face Inference Endpoint: {os.environ.get('HF_ENDPOINT_URL')}")
            self.client = OpenAI(
                base_url=os.environ.get("HF_ENDPOINT_URL"),
                api_key=os.environ.get("HF_API_TOKEN")
            )
            # The model name is required by the API
            self.MODEL = "adarsh-k-tiwari/saulm-7b-grace" 
            self.api_type = "huggingface"

        elif os.environ.get("AZURE_ML_ENDPOINT_URL") and os.environ.get("AZURE_ML_API_KEY"):
            self.endpoint_url = os.environ.get("AZURE_ML_ENDPOINT_URL")
            self.api_key = os.environ.get("AZURE_ML_API_KEY")
            self.client = requests.Session()
            self.api_type = "azure_ml"
            self.MODEL = "saulm-7b-azure"
            logger.info(f"Using custom Azure ML Endpoint: {self.endpoint_url}")
        
        else:
            raise ValueError("No API key found. Set OPENAI_API_KEY, XAI_API_KEY, GEMINI_API_KEY, or (AZURE_ML_ENDPOINT_URL and AZURE_ML_API_KEY) in environment")
    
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

        SYSTEM_PROMPT = rules
        # Convert context to JSON string if it's a dictionary
        if isinstance(self.context, dict):
            QUERY = json.dumps(self.context, indent=2)
        else:
            QUERY = self.context
        
        # Handle different API types
        if self.api_type == "gemini":
            # Gemini API format
            full_prompt = f"{SYSTEM_PROMPT}\n\n{QUERY}" + "\nLet's think step by step."
            response = self.client.generate_content(
                full_prompt,
                generation_config={
                    "temperature": 0.2
                }
            )
            content = response.text

        elif self.api_type == "azure_ml":
            # We combine the system rules and the RAG context JSON here.
            full_prompt = f"{SYSTEM_PROMPT}\n\n{QUERY}" + "\nLet's think step by step."
            
            # This is the payload your *new* score.py will expect
            payload = {
                "prompt": full_prompt
            }
            
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            }
            
            logger.info("Sending request to Azure ML Endpoint...")
            
            try:
                response = self.client.post(self.endpoint_url, data=json.dumps(payload), headers=headers)
                response.raise_for_status() # Raise an error on a bad status (4xx, 5xx)
                
                response_json = response.json()
                
                # We assume your score.py returns {"generated_text": "..."}
                if "generated_text" not in response_json:
                    logger.error(f"Azure ML response missing 'generated_text' key. Got: {response_json}")
                    raise ValueError(f"Azure ML response missing 'generated_text' key. Got: {response_json}")
                    
                content = response_json["generated_text"]
                
            except requests.exceptions.RequestException as e:
                logger.error(f"HTTP Request to Azure ML failed: {e}")
                if e.response:
                    logger.error(f"Response body: {e.response.text}")
                raise
        
        elif self.api_type == "huggingface":
            full_prompt = f"{SYSTEM_PROMPT}\n\n{QUERY}" + "\nLet's think step by step."
            
            logger.info("Sending request to Hugging Face Endpoint...")
            
            # Use the OpenAI-compatible client, just like the playground
            response = self.client.chat.completions.create(
                model=self.MODEL,
                messages=[
                    # The HF/llama.cpp server just needs one 'user' message
                    {"role": "user", "content": full_prompt}
                ],
                max_tokens=8192,
                temperature=0.2
            )
            content = response.choices[0].message.content

        else:
            # OpenAI-compatible API (OpenAI and Grok)
            response = self.client.chat.completions.create(
                model=self.MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": QUERY}
                ],
                temperature=0.2  # Lower for determinism
            )
            content = response.choices[0].message.content
        
        logger.info("System prompt: " + SYSTEM_PROMPT)
        logger.info("User prompt: " + QUERY)
        
        # Handle both string and dict contexts for logging
        if isinstance(self.context, dict):
            query_for_log = self.context
        else:
            query_for_log = json.loads(QUERY)
        input_dict = {"System": SYSTEM_PROMPT, "Query": query_for_log}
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
            
            # Extract cited sources and filter hierarchical results
            if self.output_path is not None:
                # Get original hierarchical results from context
                if isinstance(self.context, dict):
                    hierarchical_results = self.context.get('hierarchical_results', {})
                else:
                    context_dict = json.loads(self.context)
                    hierarchical_results = context_dict.get('hierarchical_results', {})
                
                # Extract and filter citations
                if hierarchical_results:
                    filtered_citations = self._extract_cited_sources(result, hierarchical_results)
                    # Add filtered citations to result
                    result['filtered_citations'] = filtered_citations
                    logger.info(f"Extracted {filtered_citations['summary']['total_results']} cited sources")
                else:
                    logger.warning("No hierarchical_results found in context, skipping citation extraction")
                
                self.save_results(result, input_dict)
        except json.JSONDecodeError:
            logger.error("JSON decode failed. Got content:\n%s", content)
            logger.error(f"Content type: {type(content)}")
            logger.error(f"Content length: {len(content) if content else 'None'}")
            raise
        return result

    def _extract_cited_sources(self, llm_result: dict, hierarchical_results: dict) -> dict:
        """
        Extract and validate cited sources from LLM response
        
        Args:
            llm_result: LLM response with 'cited_sources' field
            hierarchical_results: Original hierarchical retrieval results
            
        Returns:
            Filtered hierarchical results containing only cited sources
        """
        cited_sources = llm_result.get('cited_sources', [])
        
        if not cited_sources:
            logger.warning("No cited_sources in LLM response, trying fallback extraction")
            cited_sources = self._fallback_extract_citations(
                llm_result.get('Explanation', ''),
                hierarchical_results
            )
        
        # Build lookup by chunk_id
        chunk_id_lookup = {}
        for layer in ['federal', 'state', 'company']:
            for source in hierarchical_results.get(layer, []):
                chunk_id = source.get('chunk_id', '')
                if chunk_id:
                    chunk_id_lookup[chunk_id] = source
        
        # Filter hierarchical results to only include cited sources
        filtered_results = {
            'federal': [],
            'state': [],
            'company': []
        }
        
        for citation in cited_sources:
            chunk_id = citation.get('chunk_id', '')
            
            # Match by chunk_id (required)
            if chunk_id and chunk_id in chunk_id_lookup:
                source = chunk_id_lookup[chunk_id].copy()
                source['citation_reason'] = citation.get('reason', '')
                layer = source.get('policy_layer', 'state')  # Get layer from source
                filtered_results[layer].append(source)
                logger.info(f"Matched citation by chunk_id: {chunk_id}")
            else:
                logger.warning(f"Could not match citation: chunk_id={chunk_id} not found in retrieval results")
        
        # Maintain summary
        filtered_results['summary'] = {
            'total_results': sum(len(results) for results in filtered_results.values() if isinstance(results, list)),
            'has_federal': len(filtered_results.get('federal', [])) > 0,
            'has_state': len(filtered_results.get('state', [])) > 0,
            'has_company': len(filtered_results.get('company', [])) > 0
        }
        
        return filtered_results

    def _fallback_extract_citations(self, explanation: str, hierarchical_results: dict) -> list:
        """
        Fallback: Extract citations from natural language explanation using text matching
        
        Args:
            explanation: LLM explanation text
            hierarchical_results: Original hierarchical retrieval results
            
        Returns:
            List of cited sources (with limited accuracy)
        """
        cited_sources = []
        explanation_lower = explanation.lower()
        
        # Try to match source files mentioned in explanation
        all_sources = []
        for layer in ['federal', 'state', 'company']:
            for source in hierarchical_results.get(layer, []):
                all_sources.append({
                    'source_file': source.get('source_file', ''),
                    'page_number': source.get('page_number', ''),
                    'policy_layer': layer
                })
        
        # Simple matching: check if source filename appears in explanation
        for source in all_sources:
            source_name = source['source_file'].lower().replace('.pdf', '').replace('_', ' ')
            if any(word in explanation_lower for word in source_name.split()[:3]):  # Match first 3 words
                cited_sources.append({
                    'source_file': source['source_file'],
                    'page_number': source['page_number'],
                    'policy_layer': source['policy_layer'],
                    'reason': 'Extracted from explanation'
                })
        
        return cited_sources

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
            
            # Preserve filtered citations if available
            if "filtered_citations" in result:
                json_context["filtered_citations"] = result["filtered_citations"]
            
            json.dump(json_context, f, indent=2, ensure_ascii=False)
        filename = "retrieval_input_llm.json"
        filepath = os.path.join(self.output_path, filename)
        with open(filepath, 'w', encoding = "utf-8") as f:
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