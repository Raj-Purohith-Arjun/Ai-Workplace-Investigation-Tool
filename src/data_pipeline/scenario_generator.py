"""
Generate synthetic legal scenarios using OpenAI GPT or Grok API.
Saves output to a JSON file with balanced labels.
"""

# Import necessary libraries
import os
import json
import random
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

# Setup logging
from src.utils.logger_config import logger

# Configuration
API_CHOICE = "grok"  # Change to "gpt" or "grok"
NUM_SCENARIOS = 1000
OUTPUT_FILE = "data/synthetic/generated_scenarios.json"


# Initialize API clients
if API_CHOICE == "gpt":
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    MODEL = "gpt-4o"
    logger.info("Using OpenAI GPT API")
elif API_CHOICE == "grok":
    GROK_API_KEY = os.environ.get("XAI_API_KEY")
    client = OpenAI(api_key=os.environ.get("XAI_API_KEY"), base_url="https://api.x.ai/v1")
    MODEL = "grok-4-fast"
    logger.info("Using Grok API")
else:
    raise ValueError("API_CHOICE must be 'gpt' or 'grok'")

# System prompt
SYSTEM_PROMPT = """You are a legal scenario generator for employer-facing HR investigations. 
Produce 1 scenario in strict JSON (no extra text). Use Texas as the state. 

Your output must be valid JSON with this exact structure:
{
  "id": "unique_id_XXXX",
  "scenario_text": "Plain-language scenario a manager would enter (1-3 short paragraphs).",
  "alleged_issue": "Harassment / Safety / Overtime / Attendance / Data Privacy / Discrimination / Retaliation / Other",
  "label": "broken / not_broken / uncertain",
  "evidence_needed": ["item 1", "item 2", "item 3"],
  "citations": [
    {   "text": "Relevant law or policy text excerpt", 
        "source": "e.g. Texas Labor Code Section XYZ",
        "page_number": 12  # page number where this citation is found,
        "level": "federal / state / company"
    }
],
}

Balance your outputs to produce roughly equal numbers of broken/not_broken/uncertain labels.
Avoid legal advice language (no "should" or "must" as instruction to user).
Base scenarios on realistic Texas employment situations."""

# User prompt template
USER_PROMPT_TEMPLATE = """Generate scenario #{scenario_num} with label: {target_label}

Create a realistic Texas employment scenario that results in a "{target_label}" determination.
Include relevant facts, applicable laws/policies from the hierarchy, and identify missing evidence.

Output ONLY valid JSON. No markdown, no explanations, just the JSON object."""


def generate_scenario(scenario_num, target_label):
    """Generate scenario using OpenAI GPT or Grok"""
    user_prompt = USER_PROMPT_TEMPLATE.format(
        scenario_num=scenario_num,
        target_label=target_label
    )
    try:
        logger.info("Sending prompt to API...")
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.8,
            response_format={"type": "json_object"}
        )
        content = response.choices[0].message.content
        logger.info("Received response")
        return json.loads(content)
    except Exception as e:
        logger.error(f"Error logging user prompt: {str(e)}")
        raise


def main():
    """Generate multiple scenarios with balanced labels"""
    scenarios = []
    
    # Create balanced list of target labels
    labels = ["broken", "not_broken", "uncertain"]
    target_labels = (labels * (NUM_SCENARIOS // 3 + 1))[:NUM_SCENARIOS]
    random.shuffle(target_labels)
    
    logger.info(f"Generating {NUM_SCENARIOS} scenarios using {API_CHOICE.upper()}...")
    
    for i, target_label in enumerate(target_labels, 1):
        logger.info(f"\nGenerating scenario {i}/{NUM_SCENARIOS} (target: {target_label})...")
        
        try:
            scenario = generate_scenario(i, target_label)
            
            # Ensure unique ID
            scenario["id"] = f"scenario_{i:04d}"
            
            scenarios.append(scenario)
            logger.info(f"Generated: {scenario['alleged_issue']} - {scenario['label']}")
            
        except Exception as e:
            logger.error(f"Error generating scenario {i}: {str(e)}")
            continue
    
    # Save to file
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(scenarios, f, indent=2, ensure_ascii=False)
    
    logger.info(f"\n{'='*60}")
    logger.info(f"Successfully generated {len(scenarios)} scenarios")
    logger.info(f"Saved to: {OUTPUT_FILE}")
    
    # log summary
    label_counts = {}
    for scenario in scenarios:
        label = scenario.get("label", "unknown")
        label_counts[label] = label_counts.get(label, 0) + 1
    
    logger.info(f"\nLabel distribution:")
    for label, count in sorted(label_counts.items()):
        logger.info(f"  {label}: {count}")


if __name__ == "__main__":
    # Check if API keys are set
    if API_CHOICE == "gpt" and not os.environ.get("OPENAI_API_KEY"):
        logger.info("Error: OPENAI_API_KEY environment variable not set")
        exit(1)
    elif API_CHOICE == "grok" and not os.environ.get("XAI_API_KEY"):
        logger.info("Error: XAI_API_KEY environment variable not set")
        exit(1)
    
    main()