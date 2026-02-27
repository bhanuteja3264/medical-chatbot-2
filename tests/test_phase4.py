"""Quick checkpoint tests for Steps 16-20."""
import asyncio
import sys


async def test_step17():
    from agents.specialists import MultiAgentCoordinator
    from agents.base_agent import AgentMessage

    coord = MultiAgentCoordinator()
    msg = AgentMessage(
        sender_agent_id="test",
        receiver_agent_id="L3",
        message_type="task",
        payload={"query": "sepsis ICU renal failure"},
        trace_id="t2",
        session_id="s2",
    )
    result = await coord.run(msg)
    consulted = result.payload.get("specialists_consulted", [])
    print("Consulted:", consulted)
    print("ICU:", "specialist_icu" in result.payload)
    print("Nephro:", "specialist_nephrology" in result.payload)
    print("Step 17 OK")


async def test_step18():
    from agents.environment_state import EnvironmentStateAgent
    from agents.decision_maker import DecisionMakerAgent
    from agents.reasoning import AbductiveReasoningAgent
    from agents.base_agent import AgentMessage

    # L4
    env = EnvironmentStateAgent()
    msg = AgentMessage(
        sender_agent_id="test",
        receiver_agent_id="L4",
        message_type="task",
        payload={"query": "sepsis treatment", "patient_id": ""},
        trace_id="t3",
        session_id="s3",
    )
    result = await env.run(msg)
    print("L4 (no patient):", "timeline" not in result.payload or result.payload.get("timeline") is None)

    # L5
    dm = DecisionMakerAgent()
    msg2 = AgentMessage(
        sender_agent_id="test",
        receiver_agent_id="L5",
        message_type="result",
        payload={
            "query": "Compare differential diagnosis of sepsis versus SIRS with multi-organ involvement and step-by-step management protocol?",
            "response": "test response",
        },
        trace_id="t3",
        session_id="s3",
    )
    r2 = await dm.run(msg2)
    print("L5 depth:", r2.payload.get("info_depth"))
    print("L5 complexity:", r2.payload.get("complexity_score"))

    # L6
    reason = AbductiveReasoningAgent()
    msg3 = AgentMessage(
        sender_agent_id="test",
        receiver_agent_id="L6",
        message_type="result",
        payload={"query": "patient with fever tachycardia hypotension", "response": ""},
        trace_id="t3",
        session_id="s3",
    )
    r3 = await reason.run(msg3)
    print("L6 hypotheses:", len(r3.payload.get("hypotheses", [])))
    print("L6 chain preview:", r3.payload.get("reasoning_chain", "")[:120])
    print("Step 18 OK")


async def test_step19():
    from agents.rl_agent import RLFeedbackAgent
    from agents.ontology import OntologyAgent
    from agents.dialogue_context import DialogueContextAgent
    from agents.base_agent import AgentMessage

    # L7
    rl = RLFeedbackAgent()
    msg = AgentMessage(
        sender_agent_id="test",
        receiver_agent_id="L7",
        message_type="result",
        payload={"response": "Sepsis is a life-threatening condition [MIMIC-IV | EventLog]", "confidence": 0.8},
        trace_id="t4",
        session_id="s4",
    )
    r = await rl.run(msg)
    print("L7 quality:", r.payload.get("rl_quality_score"))
    # Feedback
    update = rl.receive_feedback("t4", reward=0.9, features=r.payload.get("rl_features"))
    print("L7 feedback advantage:", update["advantage"])
    summary = rl.get_policy_summary()
    print("L7 total feedback:", summary["total_feedback"])

    # L8
    ont = OntologyAgent()
    msg2 = AgentMessage(
        sender_agent_id="test",
        receiver_agent_id="L8",
        message_type="task",
        payload={"query": "heart failure treatment"},
        trace_id="t4",
        session_id="s4",
    )
    r2 = await ont.run(msg2)
    print("L8 ICD codes:", len(r2.payload.get("ontology_icd", [])))
    print("L8 SNOMED:", len(r2.payload.get("ontology_snomed", [])))

    # L9
    ctx = DialogueContextAgent()
    msg3 = AgentMessage(
        sender_agent_id="test",
        receiver_agent_id="L9",
        message_type="task",
        payload={"query": "what about the latest labs", "patient_id": "test_p1"},
        trace_id="t4",
        session_id="s4",
    )
    r3 = await ctx.run(msg3)
    print("L9 is_followup:", r3.payload.get("is_followup"))
    print("Step 19 OK")


async def test_step20():
    from agents.parallel_task import ParallelTaskAgent
    from agents.dialogue_manager import DialogueManagerAgent
    from agents.p2p_mesh import P2PMeshAgent
    from agents.specialists.cardiology import CardiologyAgent
    from agents.base_agent import AgentMessage

    # L10
    pt = ParallelTaskAgent()
    msg = AgentMessage(
        sender_agent_id="test",
        receiver_agent_id="L10",
        message_type="task",
        payload={"query": "What is sepsis; additionally what is heart failure"},
        trace_id="t5",
        session_id="s5",
    )
    r = await pt.run(msg)
    print("L10 decomposed:", r.payload.get("was_decomposed"))
    print("L10 sub_tasks:", r.payload.get("sub_tasks"))

    # L11
    dm = DialogueManagerAgent()
    msg2 = AgentMessage(
        sender_agent_id="test",
        receiver_agent_id="L11",
        message_type="result",
        payload={
            "query": "What is sepsis?",
            "response": "Sepsis is a life-threatening organ dysfunction.",
            "hypotheses": [{"hypothesis": "Bacterial infection", "coverage": 0.8}],
            "ontology_icd": [{"icd_code": "A41", "title": "Sepsis"}],
        },
        trace_id="t5",
        session_id="s5",
    )
    r2 = await dm.run(msg2)
    print("L11 turn:", r2.payload.get("turn_number"))
    print("L11 formatted len:", len(r2.payload.get("formatted_response", "")))

    # L12
    mesh = P2PMeshAgent()
    cardio = CardiologyAgent()
    mesh.register(cardio)
    print("L12 agents:", mesh.list_agents())
    msg3 = AgentMessage(
        sender_agent_id="test",
        receiver_agent_id="L3_Cardiology",
        message_type="task",
        payload={"query": "cardiac arrhythmia"},
        trace_id="t5",
        session_id="s5",
    )
    r3 = await mesh.send("L3_Cardiology", msg3)
    print("L12 P2P result:", "specialist_cardiology" in (r3.payload if r3 else {}))
    print("L12 stats:", mesh.get_stats())
    print("Step 20 OK")


async def main():
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("17", "all"):
        await test_step17()
    if step in ("18", "all"):
        await test_step18()
    if step in ("19", "all"):
        await test_step19()
    if step in ("20", "all"):
        await test_step20()


if __name__ == "__main__":
    asyncio.run(main())
