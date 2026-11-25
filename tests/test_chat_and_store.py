from agents.chat import GenericChatRunner
from core.models import AgentDefinition
from database.store import RunStore
from retrieval.index import VectorIndex


def test_generic_chat_loading_refuses_without_evidence(tmp_path):
    agent = AgentDefinition(
        agent_name="Test Agent",
        description="Test",
        system_prompt="Use evidence.",
        target_audience="Test users",
        knowledge_base={"directory": "data"},
        selected_tools=[],
        output_contract="Answer and cite.",
        refusal_instructions="Refuse unsupported facts.",
        citation_requirements="Cite filenames.",
    )
    index = VectorIndex()
    index.index_documents([], 800, 100)
    answer, sources = GenericChatRunner().chat(agent, index, "Unknown claim")
    assert "cannot answer" in answer.lower()
    assert sources == []


def test_sqlite_run_store(tmp_path):
    store = RunStore(str(tmp_path / "test.db"))
    store.save_run("run-1", "Test", "brief", "completed")
    runs = store.list_runs()
    assert len(runs) == 1
    assert runs[0]["run_id"] == "run-1"
