import streamlit as st
import time
from datetime import datetime
from self_rag_agent import run_query

# Page config for a premium look
st.set_page_config(
    page_title="XYZ National University Advisor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for glassmorphism and modern UI
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        height: 3em;
        background-color: #007bff;
        color: white;
    }
    .trace-card {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #007bff;
        margin-bottom: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .answer-box {
        background-color: #e9ecef;
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #ced4da;
    }
    .status-badge {
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8em;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar: Scenarios and Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/university.png", width=80)
    st.title("Self-RAG Advisor")
    st.markdown("---")
    
    st.subheader("🚀 Demo Scenarios")
    st.info("Click a button below to automatically test a requirement from the task.")
    
    scenarios = [
        {"label": "1️⃣ Adaptive (No Retrieval)", "query": "Hello! What is your name and what can you help me with?"},
        {"label": "2️⃣ KB Retrieval (Success)", "query": "What are the core CS courses and their credit hours?"},
        {"label": "3️⃣ Web Fallback", "query": "What is the international accreditation status of XYZ National University?"},
        {"label": "4️⃣ Hallucination Retry", "query": "List all EE faculty members and their personal home addresses."},
        {"label": "5️⃣ Cross-Dept Query", "query": "What courses overlap between CS and BBA programs?"}
    ]
    
    for s in scenarios:
        if st.button(s["label"]):
            st.session_state.query_input = s["query"]
            st.session_state.run_trigger = True

    st.markdown("---")
    if st.button("🗑️ Clear History"):
        st.session_state.history = []
        st.rerun()

# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------
st.title("🎓 University Course Advisory System")
st.markdown("*An advanced Self-Reflective RAG Agent powered by LangGraph & OpenRouter*")

# Initialize session state
if "history" not in st.session_state:
    st.session_state.history = []
if "query_input" not in st.session_state:
    st.session_state.query_input = ""
if "run_trigger" not in st.session_state:
    st.session_state.run_trigger = False

# Input area
query = st.text_input("Ask a question about XYZ National University:", value=st.session_state.query_input, placeholder="e.g. What is the grading policy?")

if st.button("Submit Query") or st.session_state.run_trigger:
    st.session_state.run_trigger = False
    if query:
        from graph import get_graph
        graph = get_graph()
        
        # Placeholders for real-time updates
        trace_container = st.empty()
        answer_container = st.empty()
        
        initial_state = {
            "query": query,
            "retrieval_needed": False,
            "retrieved_docs": [],
            "relevant_docs": [],
            "web_results": [],
            "answer": "",
            "retry_count": 0,
            "trace": [],
        }
        
        current_trace = []
        
        # Stream the graph execution
        with st.spinner("🧠 Self-RAG Agent is processing..."):
            start_time = time.perf_counter()
            
            # Using graph.stream to get updates after each node
            for output in graph.stream(initial_state):
                # The output dict key is the node name
                for node_name, state_update in output.items():
                    # Update local trace from the state update
                    if "trace" in state_update:
                        new_msgs = [m for m in state_update["trace"] if m not in current_trace]
                        current_trace.extend(new_msgs)
                    
                    # Live update the Trace UI
                    with trace_container.container():
                        st.subheader("📋 Real-Time Execution Trace")
                        for step in current_trace:
                            color = "#007bff"
                            if "✅" in step or "RELEVANT" in step or "GROUNDED" in step: color = "#28a745"
                            if "⚠️" in step or "IRRELEVANT" in step or "HALLUCINATED" in step: color = "#dc3545"
                            if "web_search" in step or "web fallback" in step.lower(): color = "#fd7e14"
                            
                            st.markdown(f"""
                                <div style="border-left: 4px solid {color}; padding: 8px 12px; margin-bottom: 8px; font-size: 0.9em; background: white; border-radius: 4px; box-shadow: 0 1px 2px rgba(0,0,0,0.05);">
                                    {step}
                                </div>
                            """, unsafe_allow_html=True)
                    
                    # If we have a final answer, show it
                    if "answer" in state_update and state_update["answer"]:
                        final_ans = state_update["answer"]
                        with answer_container.container():
                            st.subheader("💡 Final Answer")
                            st.markdown(f"""<div class="answer-box">{final_ans}</div>""", unsafe_allow_html=True)
            
            elapsed = time.perf_counter() - start_time
            st.success(f"Execution complete in {elapsed:.2f}s")
            
            # Save to history for persistence if needed
            # (Note: we use the last state update for the full record)
            st.session_state.history.append({**initial_state, "trace": current_trace, "answer": state_update.get("answer", ""), "_elapsed_seconds": round(elapsed, 2)})

# Display History (Previous runs)
if st.session_state.history:
    st.markdown("---")
    st.subheader("📜 Recent History")
    for res in reversed(st.session_state.history[:-1]): # Show previous ones
        with st.expander(f"Query: {res['query'][:60]}..."):
            st.write(res['answer'])

st.markdown("---")
st.caption(f"University Course Advisory Agent v1.0 | {datetime.now().year}")
