"""
Streamlit HITL Dashboard – Human-in-the-Loop physician review interface.

Run with::

    streamlit run hitl/dashboard.py

Features
--------
1. Displays HITL queue items (low-confidence responses awaiting review)
2. Allows physician to rate / approve / reject each response
3. Sends feedback to RLFeedbackAgent for policy updates
4. Shows queue statistics and feedback history
"""

from __future__ import annotations

import sys
import os
from pathlib import Path

# Ensure project root is on sys.path so agent imports work
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import asyncio
from datetime import datetime
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Helpers – agent access (singleton)
# ---------------------------------------------------------------------------

_orch = None


def _get_orchestrator():
    global _orch
    if _orch is None:
        from agents.orchestrator import Orchestrator
        _orch = Orchestrator()
        _orch._ensure_agents()
    return _orch


def _run_async(coro):
    """Run an async coroutine from synchronous Streamlit context."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                return pool.submit(asyncio.run, coro).result()
        else:
            return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)


# ---------------------------------------------------------------------------
# Main dashboard
# ---------------------------------------------------------------------------

def main():
    """Streamlit dashboard entry-point."""
    try:
        import streamlit as st
    except ImportError:
        print("ERROR: streamlit is not installed. Run: pip install streamlit")
        return

    st.set_page_config(
        page_title="Medical AI – HITL Dashboard",
        page_icon="⚕️",
        layout="wide",
    )

    st.title("⚕️ Human-in-the-Loop Review Dashboard")
    st.markdown(
        "Review low-confidence AI responses before they reach patients. "
        "Rate and provide feedback to improve the RL policy."
    )

    # ------------------------------------------------------------------
    # Sidebar – Controls & Stats
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("Controls")
        if st.button("🔄 Refresh Queue"):
            st.rerun()

        st.divider()
        st.header("Statistics")

        orch = _get_orchestrator()
        queue = orch.hitl_agent.get_queue()
        st.metric("Pending Reviews", len(queue))
        st.metric("HITL Threshold", orch.hitl_agent.threshold)

        # RL feedback stats
        if orch._rl_agent:
            fb_count = len(getattr(orch._rl_agent, "feedback_log", []))
            st.metric("Total Feedback Given", fb_count)

        st.divider()
        st.header("Session")

        # Test query injection for demo
        with st.form("test_query_form"):
            test_query = st.text_area(
                "Send test query (populates queue if low-confidence)",
                value="What is the treatment for rare tropical disease X?",
            )
            submitted = st.form_submit_button("Send Test Query")
            if submitted and test_query:
                result = _run_async(
                    orch.process_query(test_query, "dashboard-test")
                )
                st.success(f"Query processed. Confidence: {result.get('confidence', 'N/A')}")
                st.rerun()

    # ------------------------------------------------------------------
    # Main Area – Queue Display
    # ------------------------------------------------------------------
    orch = _get_orchestrator()
    queue = orch.hitl_agent.get_queue()

    if not queue:
        st.info(
            "✅ No items pending review. All responses met the confidence threshold "
            f"({orch.hitl_agent.threshold:.0%})."
        )

        # Show feedback history if available
        if orch._rl_agent and getattr(orch._rl_agent, "feedback_log", []):
            st.subheader("📊 Recent Feedback History")
            import pandas as pd

            log = orch._rl_agent.feedback_log[-20:]  # last 20
            df = pd.DataFrame(log)
            st.dataframe(df, use_container_width=True)

        return

    st.subheader(f"📋 Pending Reviews ({len(queue)} items)")

    # Build dataframe overview
    import pandas as pd

    overview_data = []
    for i, msg in enumerate(queue):
        overview_data.append({
            "Index": i + 1,
            "Trace ID": msg.trace_id[:12] + "...",
            "Session": msg.session_id[:12] + "..." if msg.session_id else "",
            "Query": (msg.payload.get("query", ""))[:80],
            "Confidence": f"{msg.payload.get('confidence', 0):.2%}",
            "Threshold": f"{orch.hitl_agent.threshold:.2%}",
        })

    df = pd.DataFrame(overview_data)
    st.dataframe(df, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # Per-item review forms
    # ------------------------------------------------------------------
    st.divider()
    st.subheader("Review Individual Items")

    for i, msg in enumerate(queue):
        with st.expander(
            f"Item {i + 1}: {msg.payload.get('query', '')[:60]}… "
            f"(conf: {msg.payload.get('confidence', 0):.2%})",
            expanded=(i == 0),
        ):
            col1, col2 = st.columns([2, 1])

            with col1:
                st.markdown("**Query:**")
                st.text(msg.payload.get("query", ""))

                st.markdown("**AI Response:**")
                response = msg.payload.get("response", "")
                if isinstance(response, str):
                    st.text_area(
                        "Response",
                        value=response[:2000],
                        height=200,
                        disabled=True,
                        key=f"resp_{i}",
                    )
                else:
                    st.write(response)

                # Hypotheses if available
                hypotheses = msg.payload.get("hypotheses", [])
                if hypotheses:
                    st.markdown("**Hypotheses:**")
                    for h in hypotheses[:5]:
                        st.write(f"- {h}")

            with col2:
                st.markdown("**Metadata:**")
                st.json({
                    "trace_id": msg.trace_id,
                    "session_id": msg.session_id,
                    "confidence": msg.payload.get("confidence", 0),
                    "depth": msg.payload.get("depth", "N/A"),
                })

            # Review form
            with st.form(f"review_form_{i}"):
                st.markdown("**Physician Review:**")

                action = st.radio(
                    "Decision",
                    ["Approve", "Reject", "Needs Revision"],
                    key=f"action_{i}",
                    horizontal=True,
                )

                rating = st.slider(
                    "Quality Rating",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.5,
                    step=0.1,
                    key=f"rating_{i}",
                )

                comment = st.text_area(
                    "Comments (optional)",
                    key=f"comment_{i}",
                    placeholder="Add clinical notes or correction details...",
                )

                review_submitted = st.form_submit_button(
                    "Submit Review", type="primary"
                )

                if review_submitted:
                    # Send feedback to RLFeedbackAgent
                    if orch._rl_agent:
                        try:
                            _run_async(orch._rl_agent.receive_feedback(rating))
                        except Exception as exc:
                            st.warning(f"RL feedback error: {exc}")

                    # Remove item from queue
                    orch.hitl_agent.queue = [
                        m for m in orch.hitl_agent.queue
                        if m.trace_id != msg.trace_id
                    ]

                    st.success(
                        f"✅ Review submitted: {action} (rating: {rating:.1f})"
                    )
                    st.rerun()

    # ------------------------------------------------------------------
    # Bulk actions
    # ------------------------------------------------------------------
    st.divider()
    col_a, col_b = st.columns(2)

    with col_a:
        if st.button("✅ Approve All (rating = 0.8)", type="secondary"):
            if orch._rl_agent:
                for _ in queue:
                    _run_async(orch._rl_agent.receive_feedback(0.8))
            orch.hitl_agent.clear_queue()
            st.success("All items approved.")
            st.rerun()

    with col_b:
        if st.button("🗑️ Clear Queue", type="secondary"):
            orch.hitl_agent.clear_queue()
            st.warning("Queue cleared without feedback.")
            st.rerun()


if __name__ == "__main__":
    main()
