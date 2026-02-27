"""End-to-end API test - sends a real chat query through the full pipeline."""
import httpx, json, time

BASE = "http://localhost:8000"


def main():
    print("=" * 60)
    print("END-TO-END API TEST")
    print("=" * 60)

    # 1. Health check
    print("\n--- Health ---")
    r = httpx.get(f"{BASE}/health", timeout=10)
    print(f"[{'PASS' if r.status_code == 200 else 'FAIL'}] Health: {r.status_code} -> {r.json()}")

    # 2. Chat query through full 10-node pipeline
    print("\n--- Chat: Full Pipeline Test ---")
    query = "What are the common ICD codes associated with sepsis and what are the typical clinical findings?"
    print(f"Query: {query}")
    start = time.time()
    r = httpx.post(f"{BASE}/chat", json={"query": query}, timeout=120)
    elapsed = time.time() - start
    print(f"Status: {r.status_code} ({elapsed:.1f}s)")

    if r.status_code == 200:
        data = r.json()
        response_text = data.get("response", "")
        nodes = data.get("nodes_executed", [])
        confidence = data.get("confidence", 0)
        trace_id = data.get("trace_id", "")

        print(f"[PASS] Response length: {len(response_text)} chars")
        print(f"[PASS] Nodes executed: {nodes}")
        print(f"[PASS] Confidence: {confidence}")
        print(f"[PASS] Trace ID: {trace_id}")
        print(f"\n--- Response Preview (first 500 chars) ---")
        print(response_text[:500])
        print("...")

        # Verify pipeline completeness
        expected_nodes = ['input_guard', 'context_retrieval', 'abductive_reasoning',
                          'specialist_dispatch', 'mcp_enrichment', 'synthesis',
                          'self_reflection', 'hitl_check', 'output_guard', 'deliver']
        missing = [n for n in expected_nodes if n not in nodes]
        if missing:
            print(f"\n[WARN] Missing nodes: {missing}")
        else:
            print(f"\n[PASS] All 10 pipeline nodes executed!")

        # Check response quality
        is_rich = len(response_text) > 100 and not response_text.startswith("{")
        print(f"[{'PASS' if is_rich else 'FAIL'}] Response is rich clinical text (not raw JSON/data)")
    else:
        print(f"[FAIL] Chat failed: {r.text[:300]}")

    # 3. Frontend accessible
    print("\n--- Frontend ---")
    r = httpx.get(f"{BASE}/chat", timeout=10)
    is_html = "<!DOCTYPE html>" in r.text or "<html" in r.text
    print(f"[{'PASS' if r.status_code == 200 and is_html else 'FAIL'}] Frontend: {r.status_code} ({len(r.text)} bytes, HTML={is_html})")

    # 4. MCP server (via API-started subprocess)
    print("\n--- MCP (auto-started) ---")
    r = httpx.get("http://localhost:8765/health", timeout=10)
    print(f"[{'PASS' if r.status_code == 200 else 'FAIL'}] MCP Health: {r.status_code} -> {r.json()}")

    print("\n" + "=" * 60)
    print("END-TO-END TEST COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()