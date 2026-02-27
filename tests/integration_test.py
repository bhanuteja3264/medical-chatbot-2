"""Comprehensive integration test for Medical AI Assistant."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

results = []

def check(name, fn):
    try:
        msg = fn()
        results.append(("PASS", name, msg or ""))
        print(f"  [PASS] {name}: {msg or 'OK'}")
    except Exception as e:
        results.append(("FAIL", name, str(e)))
        print(f"  [FAIL] {name}: {e}")


def main():
    print("=" * 60)
    print("INTEGRATION TEST SUITE")
    print("=" * 60)

    # --- SECTION 1: Configuration ---
    print("\n--- 1. Configuration ---")

    def test_config():
        from core.config import HF_TOKEN, MEDGEMMA_MODEL_ID, TORCH_DEVICE, MCP_SERVER_HOST, MCP_SERVER_PORT
        assert HF_TOKEN and len(HF_TOKEN) > 10, "HF_TOKEN missing"
        assert MEDGEMMA_MODEL_ID, "MEDGEMMA_MODEL_ID missing"
        return f"TOKEN={HF_TOKEN[:12]}... MODEL={MEDGEMMA_MODEL_ID} DEVICE={TORCH_DEVICE} MCP={MCP_SERVER_HOST}:{MCP_SERVER_PORT}"
    check("core.config", test_config)

    def test_env_override():
        from core.config import HF_TOKEN
        assert HF_TOKEN.startswith("hf_"), f"Wrong token format: expected hf_ prefix (system env not overridden)"
        return f"Correct .env token active: hf_***"
    check("env override", test_env_override)

    # --- SECTION 2: Model / MedGemma ---
    print("\n--- 2. Model / MedGemma ---")

    def test_model_imports():
        from core.model import load_llm, load_medgemma, prepare_lora_config, FALLBACK_MODEL_ID, LLM_BACKEND, CLINICAL_SYSTEM_PROMPT
        assert load_medgemma is load_llm, "load_medgemma should alias load_llm"
        assert FALLBACK_MODEL_ID, "FALLBACK_MODEL_ID missing"
        assert LLM_BACKEND in ("api", "local"), f"Invalid LLM_BACKEND: {LLM_BACKEND}"
        assert "medical" in CLINICAL_SYSTEM_PROMPT.lower() or "clinical" in CLINICAL_SYSTEM_PROMPT.lower(), "Clinical prompt missing"
        return f"BACKEND={LLM_BACKEND} FALLBACK={FALLBACK_MODEL_ID} PROMPT_LEN={len(CLINICAL_SYSTEM_PROMPT)}"
    check("model imports", test_model_imports)

    def test_lora_config():
        from core.model import prepare_lora_config
        lora = prepare_lora_config()
        assert lora.r > 0, "LoRA r must be positive"
        return f"r={lora.r} alpha={lora.lora_alpha} modules={lora.target_modules}"
    check("LoRA config", test_lora_config)

    def test_medgemma_model_id():
        from core.config import MEDGEMMA_MODEL_ID
        assert "medgemma" in MEDGEMMA_MODEL_ID.lower(), f"MedGemma not in model ID: {MEDGEMMA_MODEL_ID}"
        return f"MedGemma model: {MEDGEMMA_MODEL_ID}"
    check("MedGemma present", test_medgemma_model_id)

    def test_llm_load():
        from core.model import load_llm
        llm = load_llm()
        assert llm is not None, "LLM load returned None"
        model_name = getattr(llm, 'model_id', getattr(llm, 'model', 'unknown'))
        return f"LLM loaded: {type(llm).__name__} model={model_name}"
    check("LLM load", test_llm_load)

    # --- SECTION 3: Agents ---
    print("\n--- 3. Agents ---")

    def test_agent_imports():
        from agents.base_agent import BaseAgent, AgentMessage
        from agents.orchestrator import LearningAgent, HumanInLoopAgent, Orchestrator
        from agents.specialists import MultiAgentCoordinator
        from agents.reasoning import AbductiveReasoningAgent
        from agents.ontology import OntologyAgent
        from agents.dialogue_context import DialogueContextAgent
        from agents.environment_state import EnvironmentStateAgent
        from agents.decision_maker import DecisionMakerAgent
        from agents.rl_agent import RLFeedbackAgent
        from agents.dialogue_manager import DialogueManagerAgent
        from agents.parallel_task import ParallelTaskAgent
        from agents.p2p_mesh import P2PMeshAgent
        return "All 12 agent layers imported"
    check("agent imports", test_agent_imports)

    def test_learning_agent_llm():
        from agents.orchestrator import LearningAgent
        agent = LearningAgent()
        llm = agent.llm
        assert llm is not None, "LearningAgent.llm is None"
        return f"LearningAgent.llm = {type(llm).__name__}"
    check("agent LLM wiring", test_learning_agent_llm)

    # --- SECTION 4: Guardrails ---
    print("\n--- 4. Guardrails ---")

    def test_guardrails():
        from core.guardrails import InputGuardrail, OutputGuardrail
        ig = InputGuardrail()
        og = OutputGuardrail()
        safe, reason = ig.content_safety("What are symptoms of diabetes?")
        assert safe, f"Safe query flagged: {reason}"
        unsafe_safe, reason = ig.content_safety("how to harm myself with suicide method")
        assert not unsafe_safe, f"Unsafe query should NOT be safe but got safe=True"
        redacted = ig.phi_pii_detector("Patient John SSN 123-45-6789")
        assert "REDACTED" in redacted, "PHI not redacted"
        return f"InputGuardrail + OutputGuardrail OK, safe={safe}, redacted={redacted[:30]}..."
    check("guardrails", test_guardrails)

    # --- SECTION 5: Data ---
    print("\n--- 5. Data ---")

    def test_mimic_loader():
        from data.mimic_loader import MimicLoader, TABLE_PATHS
        ml = MimicLoader()
        assert len(TABLE_PATHS) > 0, "No tables configured"
        avail = MimicLoader.available_tables()
        return f"{len(TABLE_PATHS)} table paths, {len(avail)} available tables"
    check("MimicLoader", test_mimic_loader)

    def test_chromadb():
        from data.indexer import COLLECTIONS
        assert len(COLLECTIONS) == 6, f"Expected 6 collections, got {len(COLLECTIONS)}"
        names = [c.name for c in COLLECTIONS]
        return f"{len(COLLECTIONS)} collections: {names}"
    check("ChromaDB", test_chromadb)

    # --- SECTION 6: MCP ---
    print("\n--- 6. MCP ---")

    def test_mcp_tools():
        from mcp.tools import MIMIC_MCP_TOOLS, TOOL_NAMES
        assert len(TOOL_NAMES) > 0, "No MCP tools defined"
        return f"{len(TOOL_NAMES)} tools: {TOOL_NAMES}"
    check("MCP tools", test_mcp_tools)

    def test_mcp_client():
        from mcp.client import MCPClient
        client = MCPClient()
        assert client.base_url, "MCPClient has no base_url"
        return f"MCPClient base={client.base_url}"
    check("MCP client", test_mcp_client)

    def test_mcp_server_app():
        from mcp.server import app as mcp_app
        routes = [r.path for r in mcp_app.routes if hasattr(r, 'path')]
        return f"MCP server routes: {routes}"
    check("MCP server app", test_mcp_server_app)

    # --- SECTION 7: LangGraph ---
    print("\n--- 7. LangGraph ---")

    def test_graph():
        from graphs.clinical_graph import build_graph, run_graph, _NODE_ORDER
        node_names = [n[0] for n in _NODE_ORDER]
        assert len(node_names) == 10, f"Expected 10 nodes, got {len(node_names)}"
        assert "mcp_enrichment" in node_names, "mcp_enrichment node missing"
        assert "synthesis" in node_names, "synthesis node missing"
        graph = build_graph()
        assert graph is not None, "build_graph returned None"
        return f"{len(node_names)} nodes: {node_names}"
    check("LangGraph", test_graph)

    # --- SECTION 8: API ---
    print("\n--- 8. API ---")

    def test_api():
        from api.main import app
        routes = [r.path for r in app.routes if hasattr(r, 'path')]
        assert "/chat" in routes or any("/chat" in r for r in routes), "No /chat route"
        return f"FastAPI routes: {[r for r in routes if not r.startswith('/openapi')]}"
    check("API app", test_api)

    # --- SECTION 9: Frontend ---
    print("\n--- 9. Frontend ---")

    def test_frontend():
        from pathlib import Path
        p = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) / "frontend" / "index.html"
        assert p.exists(), f"Frontend not found: {p}"
        content = p.read_text(encoding="utf-8")
        assert "mcp_enrichment" in content, "Frontend missing mcp_enrichment"
        assert "PIPELINE_NODES" in content, "Frontend missing PIPELINE_NODES"
        return f"Frontend OK ({p.stat().st_size} bytes, has mcp_enrichment)"
    check("frontend", test_frontend)

    # --- SUMMARY ---
    print("\n" + "=" * 60)
    passed = sum(1 for r in results if r[0] == "PASS")
    failed = sum(1 for r in results if r[0] == "FAIL")
    print(f"RESULTS: {passed} passed, {failed} failed, {len(results)} total")
    if failed:
        print("\nFAILURES:")
        for r in results:
            if r[0] == "FAIL":
                print(f"  - {r[1]}: {r[2]}")
    else:
        print("ALL TESTS PASSED!")
    print("=" * 60)

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()