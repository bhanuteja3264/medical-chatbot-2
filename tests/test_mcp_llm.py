"""Test MCP server and LLM invoke."""
import sys, os, json
sys.path.insert(0, r"D:\Medical Project\medical_ai_assistant")

import httpx

print("=" * 50)
print("MCP SERVER TEST")
print("=" * 50)

try:
    r = httpx.get("http://localhost:8765/health", timeout=10)
    print(f"[PASS] Health: {r.status_code} -> {r.json()}")
except Exception as e:
    print(f"[FAIL] Health: {e}")

try:
    r = httpx.get("http://localhost:8765/tools", timeout=10)
    tools = r.json()
    print(f"[PASS] Tools: {len(tools)} tools")
    for t in tools:
        print(f"  - {t['name']}")
except Exception as e:
    print(f"[FAIL] Tools: {e}")

try:
    r = httpx.post("http://localhost:8765/tools/disorder_icd_lookup", json={"keyword": "sepsis"}, timeout=30)
    result = r.json()
    print(f"[PASS] disorder_icd_lookup(sepsis): {len(str(result))} chars")
except Exception as e:
    print(f"[FAIL] disorder_icd_lookup: {e}")

try:
    r = httpx.post("http://localhost:8765/tools/icd_snomed_mapping", json={"icd_code": "A41"}, timeout=30)
    result = r.json()
    print(f"[PASS] icd_snomed_mapping(A41): {len(str(result))} chars")
except Exception as e:
    print(f"[FAIL] icd_snomed_mapping: {e}")

print()
print("=" * 50)
print("LLM INVOKE TEST")
print("=" * 50)

from core.model import load_llm
llm = load_llm()
print(f"LLM type: {type(llm).__name__}")
print(f"LLM model: {getattr(llm, 'model_id', 'unknown')}")

try:
    response = llm.invoke("What are the main symptoms of Type 2 Diabetes?")
    print(f"[PASS] LLM invoke: {len(response)} chars")
    print(f"Response preview: {response[:200]}...")
except Exception as e:
    print(f"[FAIL] LLM invoke: {e}")

print()
print("DONE")
