import os
import json
import logging
from llama_cpp import Llama

# Global variable to hold the loaded model
model = None

def init():
    """
    This function is called when the container is initialized.
    It loads the model into a global variable.
    """
    global model
    model_dir = os.getenv("AZUREML_MODEL_DIR")
    
    # Make sure this filename is correct!
    model_file = "saulm-7b-Q4_K_M.gguf" 
    model_path = os.path.join(model_dir, model_file)

    if not os.path.exists(model_path):
        logging.error(f"Model file not found at: {model_path}")
        return

    logging.info(f"Loading model from: {model_path}")
    
    try:
        # Load the GGUF model using llama-cpp-python
        model = Llama(
            model_path=model_path,
            n_ctx=4096,      
            n_threads=4,
            n_batch=512,    
            verbose=True    
        )
        logging.info("Model loaded successfully.")
        
    except Exception as e:
        logging.error(f"Error loading model: {e}")
        model = None

def run(raw_data):
    """
    This function is called for every inference request.
    It now expects a single 'prompt' containing the full rules + RAG context.
    """
    global model
    
    if model is None:
        return json.dumps({"error": "Model is not loaded."}), 500

    logging.info("Received request...")
    
    try:
        # 1. Parse the incoming JSON
        data = json.loads(raw_data)
        
        # 2. Get the full prompt (which contains rules + RAG context)
        full_prompt = data.get('prompt')

        if full_prompt is None:
            return json.dumps({"error": "No 'prompt' key in request."}), 400

        # 3. Define inference parameters
        output = model.create_completion(
            full_prompt,
            max_tokens=1024,
            stop=["User:", "```"], # Stop if it tries to hallucinate a new user
            temperature=0.2,
            echo=False       
        )
        
        # 4. Extract the generated text from the response
        response_text = output['choices'][0]['text']
        
        # 5. Return the response as JSON
        return json.dumps({"generated_text": response_text})
        
    except Exception as e:
        logging.error(f"Error during inference: {e}")
        return json.dumps({"error": str(e)}), 500