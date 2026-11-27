import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="ForgeAI",
    page_icon="F",
    layout="wide",
)

project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from agents.chat import GenericChatRunner
from core.config import apply_streamlit_secrets
from core.pipeline import ForgeAIPipeline
from core.models import AgentDefinition
from database.store import RunStore
from documents.processor import process_uploads
from retrieval.index import VectorIndex

secret_paths = (
    Path.home() / ".streamlit" / "secrets.toml",
    Path(__file__).resolve().parents[1] / ".streamlit" / "secrets.toml",
)
if any(path.is_file() for path in secret_paths):
    try:
        apply_streamlit_secrets(dict(st.secrets))
    except FileNotFoundError:
        pass

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(135deg, #091426 0%, #111936 100%); color: #e9edff; }
    section[data-testid="stSidebar"] { background: #0d1730; }
    h1, h2, h3 { color: #f4f6ff; }
    .metric-card, .forge-card { background: #151f42; border: 1px solid #2e3c72;
      border-radius: 14px; padding: 1rem; }
    .stProgress > div > div > div > div { background: #7c83e8; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("ForgeAI")
st.caption("The agent that builds agents")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Create Agent",
        "Requirements",
        "Agent Configuration",
        "Evaluation",
        "Optimization",
        "Reports",
        "Chat Playground",
    ],
)

if "latest_run" not in st.session_state:
    st.session_state.latest_run = None

if page == "Home":
    st.subheader("Project overview")
    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="metric-card"><b>Pipeline</b><br>Intake → Generate → Evaluate → Optimize</div>', unsafe_allow_html=True)
    c2.markdown('<div class="metric-card"><b>Optimization</b><br>Up to 3 hosted iterations; local Ollama gives a fast initial report</div>', unsafe_allow_html=True)
    c3.markdown('<div class="metric-card"><b>Grounding</b><br>Refusal-first knowledge boundaries</div>', unsafe_allow_html=True)
    st.write("Recent runs")
    runs = RunStore().list_runs()
    if runs:
        st.dataframe(pd.DataFrame(runs)[["run_id", "project_name", "status", "created_at"]])
    else:
        st.info("No runs yet. Create an agent to begin.")

elif page == "Create Agent":
    brief = st.text_area("One-paragraph requirement", height=150)
    uploads = st.file_uploader(
        "Knowledge documents",
        type=["pdf", "docx", "txt", "csv"],
        accept_multiple_files=True,
    )
    if st.button("Run ForgeAI", type="primary"):
        if not brief.strip():
            st.error("Enter a brief.")
        else:
            with st.spinner("1/5 Inspecting documents"):
                uploaded = [(file.name, file.getvalue()) for file in uploads]
                documents = process_uploads(uploaded) if uploaded else []
                st.session_state.chat_documents = documents
            with st.spinner("2/5 Generating requirements"):
                pipeline = ForgeAIPipeline()
            progress_label = st.empty()
            progress_bar = st.progress(0)

            def show_progress(pass_name: str, completed: int, total: int) -> None:
                progress_label.info(
                    f"{pass_name}: case {min(completed + 1, total)} of {total}"
                )
                progress_bar.progress(completed / total if total else 0)

            try:
                result = pipeline.run(brief, documents, show_progress)
            except Exception as exc:
                st.error(f"Agent generation failed: {exc}")
                st.stop()
            st.session_state.latest_run = result
            progress_label.success("Evaluation and optimization complete.")
            progress_bar.progress(1.0)
            st.success(f"Completed run {result['run_id']}")

elif page in {"Requirements", "Agent Configuration", "Evaluation", "Optimization", "Reports", "Chat Playground"}:
    result = st.session_state.latest_run
    if not result:
        st.info("Create an agent first.")
    elif page == "Requirements":
        st.subheader("Generated requirements")
        st.json(result["requirements"])
        st.subheader("Groundability")
        st.json(result["groundability"])
    elif page == "Agent Configuration":
        st.subheader("Reusable agent definition")
        st.json(result["agent"])
    elif page == "Evaluation":
        st.subheader("Generated test cases")
        st.dataframe(pd.DataFrame(result["test_cases"]))
        st.subheader("Final per-case results")
        st.dataframe(pd.DataFrame(result["final_results"]))
    elif page == "Optimization":
        st.subheader("Iteration history")
        st.dataframe(pd.DataFrame(result["iteration_history"]))
    elif page == "Reports":
        st.subheader("Final quality report")
        st.metric("Initial score", f"{result['report']['initial_score']:.1%}")
        st.metric("Final score", f"{result['report']['final_score']:.1%}")
        st.json(result["report"])
    elif page == "Chat Playground":
        st.subheader("Interact with the generated agent")
        question = st.text_input("Question")
        if st.button("Send") and question:
            agent = AgentDefinition.model_validate(result["agent"])
            documents = st.session_state.get("chat_documents")
            if not documents:
                st.warning("The run documents are not retained in this session. Re-create the agent to load them.")
            else:
                index = VectorIndex()
                index.index_documents(documents, agent.chunk_size, agent.chunk_overlap)
                answer, citations = GenericChatRunner().chat(agent, index, question)
                st.markdown(answer)
                if citations:
                    st.caption("Sources: " + ", ".join(
                        sorted({citation["document"] for citation in citations})
                    ))
