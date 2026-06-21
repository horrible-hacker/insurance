from langchain_ollama import ChatOllama

# Relative imports
from schemas import AuditorOutput
from state import ClaimState

def run_auditor_agent(state: ClaimState) -> dict:
    """
    Agent 3: Risk & Fraud Auditor.
    Cross-references visual findings with user history to make a final decision.
    """
    print(f"--> [Agent 3] Synthesizing final decision for user {state['user_id']}...")

    # Bind the schema to the TEXT model (much faster for logic-only tasks)
    llm = ChatOllama(model="qwen2.5vl:3b", temperature=0.0).with_structured_output(AuditorOutput)    # Check if Agent 1 flagged it as invalid. If so, fail early.
    if not state.get("valid_image") or not state.get("evidence_standard_met"):
        return {
            "claim_status": "not_enough_information",
            "claim_status_justification": f"System rejected claim at triage. Reason: {state.get('evidence_standard_met_reason')}",
            "risk_flags": ["damage_not_visible"],
            "severity": "unknown"
        }

    # 1. Prepare the synthesis prompt
    prompt_text = (
        f"You are a claims auditor. Review the findings and output the final claim status.\n"
        f"User Statement: '{state['user_claim']}'\n"
        f"Visual AI Found: '{state['issue_type']}' on the '{state['object_part']}'\n"
        f"User History Summary: {state['user_history_summary']}\n\n"
        "Instructions:\n"
        "1. Compare the visual findings to the user statement. If they match, status is 'supported'. If completely different, 'contradicted'.\n"
        "2. Check the user history. If they have high past claims or history flags, add 'user_history_risk' to risk_flags.\n"
        "3. Estimate severity based on the issue type."
    )
    
    # 2. Execute text reasoning
    # 2. Execute text reasoning
    try:
        response = llm.invoke(prompt_text)
        
        # --- NEW: CHAIN OF THOUGHT LOGGING ---
        print(f"\n    [⚖️ Agent 3: Auditor Thoughts]")
        print(f"    | Story Seen   : User claims: '{state['user_claim']}'")
        print(f"    | Visuals Seen : AI found '{state['issue_type']}' on the '{state['object_part']}'.")
        print(f"    | History Seen : {state['user_history_summary']}")
        print(f"    | Decision     : Status marked as '{response.claim_status}'. Severity: {response.severity}.")
        print(f"    | Justification: {response.claim_status_justification}")
        print(f"    --------------------------------------------------")
        
        return {
            "claim_status": response.claim_status,
            "claim_status_justification": response.claim_status_justification,
            "risk_flags": response.risk_flags,
            "severity": response.severity
        }
    except Exception as e:
        print(f"    [!] Auditor Error: {e}")
        return {
            "claim_status": "not_enough_information",
            "claim_status_justification": f"Auditor failed to process logic: {e}",
            "risk_flags": ["manual_review_required"],
            "severity": "unknown"
        }