## main file for streamlit app
import os
import sys
import json
import streamlit as st
from functools import lru_cache
from dotenv import load_dotenv

# Load environment variables from .env file
# Ensure we load from the project root directory
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
ENV_PATH = os.path.join(PROJECT_ROOT, ".env")
load_dotenv(ENV_PATH)

# Ensure project root is on sys.path so `src` imports work when run via Streamlit
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Import only when needed to avoid loading models at startup
# This prevents segmentation faults during Streamlit initialization


@st.cache_resource
def get_ranker():
    """Lazily initialize ranker - only loads when first called"""
    from src.retrieval.ranker import create_ranker
    return create_ranker()


def get_llm_classifier():
    """Helper to import LLM classifier when needed"""
    from src.model_script.llm_classifier import llm_predict_from_object
    return llm_predict_from_object


def run_pipeline(query: str, top_k: int = 5):
    ranker = get_ranker()
    
    # Use hierarchical retrieval
    hierarchical_results = ranker.get_top_k_hierarchical(query, top_k_per_layer=top_k)
    output_data = {"query": query, "hierarchical_results": hierarchical_results}

    # Ensure results dir
    os.makedirs("results", exist_ok=True)
    with open("results/retrieval_results.json", "w") as f:
        json.dump(output_data, f, indent=2)

    llm_predict = get_llm_classifier()
    llm_result = llm_predict(output_data, "results")
    with open("results/retrieval_results_llm.json") as f:
        final_json = json.load(f)
    return final_json


def render_message(role: str, content: str):
    avatar = "👤" if role == "user" else "⚖️"
    with st.chat_message(role, avatar=avatar):
        prefix_class = "prefix-user" if role == "user" else "prefix-grace"
        prefix = "USER:" if role == "user" else "GRACE:"
        st.markdown(f"<span class='{prefix_class}'>{prefix}</span> {content}", unsafe_allow_html=True)


def render_references(result_json: dict):
    """Render citations grouped by policy layer - only show cited sources"""
    
    # Check for filtered citations first (LLM-used sources)
    if "filtered_citations" in result_json:
        hierarchical_results = result_json["filtered_citations"]
        citation_header = "Cited Sources (Used by LLM)"
    elif "hierarchical_results" in result_json:
        hierarchical_results = result_json["hierarchical_results"]
        citation_header = "All Retrieved Sources"
    else:
        st.info("No citation data available")
        return
    
    with st.expander(citation_header, expanded=False):
        st.markdown("### 🔴 Federal Layer (Highest Priority)")
        st.markdown("*Federal laws take precedence over state and company policies*")
        federal_results = hierarchical_results.get("federal", [])
        if federal_results:
            for i, item in enumerate(federal_results, 1):
                st.markdown(f"**Federal #{i}** - Score: {item.get('similarity_score', 0):.3f}")
                st.markdown(f"- Source: `{item.get('source_file', '')}`")
                st.markdown(f"- Page: `{item.get('page_number', '')}`")
                if item.get('citation_reason'):
                    st.markdown(f"- *Why cited: {item.get('citation_reason')}*")
                st.code(item.get("content", ""))
                st.divider()
        else:
            st.info("No federal policy matches found.")
        
        st.markdown("### 🔵 State Layer")
        st.markdown("*State laws apply when no federal violation exists*")
        state_results = hierarchical_results.get("state", [])
        if state_results:
            for i, item in enumerate(state_results, 1):
                st.markdown(f"**State #{i}** - Score: {item.get('similarity_score', 0):.3f}")
                st.markdown(f"- Source: `{item.get('source_file', '')}`")
                st.markdown(f"- Page: `{item.get('page_number', '')}`")
                if item.get('citation_reason'):
                    st.markdown(f"- *Why cited: {item.get('citation_reason')}*")
                st.code(item.get("content", ""))
                st.divider()
        else:
            st.info("No state policy matches found.")
        
        st.markdown("### 🟢 Company Layer")
        st.markdown("*Company policies are the least binding*")
        company_results = hierarchical_results.get("company", [])
        if company_results:
            for i, item in enumerate(company_results, 1):
                st.markdown(f"**Company #{i}** - Score: {item.get('similarity_score', 0):.3f}")
                st.markdown(f"- Source: `{item.get('source_file', '')}`")
                st.markdown(f"- Page: `{item.get('page_number', '')}`")
                if item.get('citation_reason'):
                    st.markdown(f"- *Why cited: {item.get('citation_reason')}*")
                st.code(item.get("content", ""))
                st.divider()
        else:
            st.info("No company policy matches found.")


def main():
    st.set_page_config(page_title="GRACE — Grounded Reasoning And Compliance Engine", page_icon="🧭", layout="wide")

    # Lightweight styling
    st.markdown(
        """
        <style>
        .block-container { padding-top: 2rem; padding-bottom: 2rem; }
        .grace-header { text-align:center; }
        .grace-title { font-size: 2.6rem; font-weight: 900; margin-bottom: .35rem;
          background: linear-gradient(90deg, #7dd3fc, #c084fc);
          -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
        .grace-subtitle { color: #cbd5e1; margin-bottom: 1.25rem; font-size: 1.1rem; }
        .label-badge { display:inline-block; padding:2px 10px; border-radius:999px; font-weight:600; font-size:0.85rem; border:1px solid #444; }
        .label-broken { background:#3b0a0a; border-color:#ef4444; color:#fecaca; }
        .label-notbroken { background:#063a20; border-color:#34d399; color:#d1fae5; }
        .label-uncertain { background:#1f2937; border-color:#93c5fd; color:#e5e7eb; }
        .stExpander > div[role='button'] { font-weight:600; }
        .code-snippet code { font-size: 0.9rem; }
        .prefix-user { font-weight: 800; color: #60a5fa; margin-right: 6px; }
        .prefix-grace { font-weight: 900; color: #c084fc; margin-right: 6px; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("""
    <div class='grace-header'>
      <div class='grace-title'>GRACE</div>
      <div class='grace-subtitle'>A Grounded Reasoning And Compliance Engine for Ethical Workplace Investigations</div>
    </div>
    """, unsafe_allow_html=True)

    # API key guard
    if not (os.environ.get("OPENAI_API_KEY") or os.environ.get("XAI_API_KEY") or os.environ.get("GEMINI_API_KEY")):
        st.warning("Set OPENAI_API_KEY, XAI_API_KEY, or GEMINI_API_KEY in your environment to enable LLM classification.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Sidebar settings
    with st.sidebar:
        st.header("Settings")
        top_k = st.slider("Top-K Results", 3, 12, 5)

    # Existing chat history
    for msg in st.session_state.messages:
        render_message(msg["role"], msg["content"])

    # User input
    prompt = st.chat_input("Describe a workplace scenario to analyze...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        render_message("user", prompt)

        with st.spinner("Running retrieval and LLM classification..."):
            try:
                result_json = run_pipeline(prompt, top_k=top_k)
            except Exception as e:
                st.error(f"Error: {e}")
                return

        # Compose assistant reply
        label = result_json.get("label", "Unknown")
        explanation = result_json.get("Explanation", "")
        label_key = label.lower().replace(" ", "")
        badge_html = f"<span class='label-badge label-{label_key}'>{label}</span>"
        assistant_md = f"{badge_html}<br/><br/>{explanation}"
        st.session_state.messages.append({"role": "assistant", "content": assistant_md})
        render_message("assistant", assistant_md)

        # References grouped by policy layer
        render_references(result_json)


if __name__ == "__main__":
    main()