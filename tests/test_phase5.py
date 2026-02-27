"""Phase 5 checkpoint tests (Steps 21-25)."""
import asyncio
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


async def test_step21():
    """Step 21: LangGraph state machine — all 9 nodes execute in order."""
    print("=== Step 21: LangGraph Clinical Graph ===")
    from graphs.clinical_graph import run_graph

    result = await run_graph("What is sepsis?", session_id="test-s21")
    trace = result.get("node_trace", [])
    print("Node trace:", trace)
    print("Trace length:", len(trace))
    expected = [
        "input_guard", "context_retrieval", "abductive_reasoning",
        "specialist_dispatch", "synthesis", "self_reflection",
        "hitl_check", "output_guard", "deliver",
    ]
    if trace == expected:
        print("Step 21 OK: All 9 nodes executed in correct order")
    else:
        print("MISMATCH - expected:", expected)
    print("Safe:", result.get("safe"))
    print("Intent:", result.get("intent"))
    print("Has response:", bool(result.get("final_response")))
    print("Confidence:", result.get("confidence"))
    print("HITL review:", result.get("requires_physician_review"))


async def test_step22():
    """Step 22: FastAPI app imports and routes work."""
    print("\n=== Step 22: FastAPI Application ===")
    from api.main import app

    # Check routes
    routes = [r.path for r in app.routes]
    print("Routes:", routes)
    assert "/health" in routes, "Missing /health"
    assert "/chat" in routes, "Missing /chat"
    assert "/ws" in routes, "Missing /ws"
    print("Step 22 OK: All routes registered")


async def test_step24():
    """Step 24: YAML contracts parse correctly."""
    print("\n=== Step 24: OpenSpec Agent Contracts ===")
    import yaml

    with open("specs/agent_contracts.yaml") as f:
        data = yaml.safe_load(f)

    agents = data.get("agents", {})
    print(f"Agent contracts: {len(agents)}")
    for name in sorted(agents.keys()):
        a = agents[name]
        print(f"  {name}: {a.get('description', '')[:60]}")
    assert len(agents) >= 12, f"Expected >=12 agents, got {len(agents)}"

    graphs = data.get("graphs", {})
    print(f"Graph contracts: {len(graphs)}")

    api = data.get("api", {})
    endpoints = api.get("endpoints", [])
    print(f"API endpoint contracts: {len(endpoints)}")

    print("Step 24 OK: All YAML parsed, no syntax errors")


async def test_step25():
    """Step 25: docker-compose.yml and Dockerfile exist and parse."""
    print("\n=== Step 25: Docker Compose ===")
    import yaml

    with open("docker-compose.yml") as f:
        data = yaml.safe_load(f)

    services = list(data.get("services", {}).keys())
    print("Services:", services)
    expected = ["redis", "chromadb", "mcp-server", "api", "hitl-dashboard"]
    for svc in expected:
        assert svc in services, f"Missing service: {svc}"

    assert os.path.exists("Dockerfile"), "Dockerfile missing"
    print("Dockerfile exists")

    assert os.path.exists("README.md"), "README.md missing"
    with open("README.md", encoding="utf-8") as f:
        readme = f.read()
    assert "docker-compose" in readme.lower(), "README missing docker docs"
    print("README has Docker documentation")

    print("Step 25 OK: docker-compose.yml valid, Dockerfile present, README updated")


async def main():
    step = int(sys.argv[1]) if len(sys.argv) > 1 else 0

    if step == 21 or step == 0:
        await test_step21()
    if step == 22 or step == 0:
        await test_step22()
    if step == 24 or step == 0:
        await test_step24()
    if step == 25 or step == 0:
        await test_step25()


if __name__ == "__main__":
    asyncio.run(main())
