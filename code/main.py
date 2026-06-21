import os
import pandas as pd
from langgraph.graph import StateGraph, END

# Import shared state and utilities
from state import ClaimState
from utils import load_context_data, get_evidence_rule, encode_and_resize_image

# Import Agents
from agents.agent_triage import run_triage_agent
from agents.agent_adjuster import run_adjuster_agent
from agents.agent_auditor import run_auditor_agent

# 1. Define the routing logic after Agent 1
def route_triage(state: ClaimState) -> str:
    """Determines where to go after Agent 1 finishes."""
    if state.get("valid_image") and state.get("evidence_standard_met"):
        return "adjuster"
    else:
        # If the image is garbage or fails rules, skip to auditor to write the rejection
        print("    [Router] Image invalid or failed rules. Skipping to Auditor.")
        return "auditor"

# 2. Build the LangGraph Workflow
def build_graph():
    workflow = StateGraph(ClaimState)

    # Add all three agents as nodes
    workflow.add_node("triage", run_triage_agent)
    workflow.add_node("adjuster", run_adjuster_agent)
    workflow.add_node("auditor", run_auditor_agent)

    # Connect the nodes to dictate the flow
    workflow.set_entry_point("triage")
    
    # Conditional routing after triage
    workflow.add_conditional_edges(
        "triage",
        route_triage,
        {
            "adjuster": "adjuster",
            "auditor": "auditor"
        }
    )
    
    # Agent 2 always passes to Agent 3
    workflow.add_edge("adjuster", "auditor")
    
    # Agent 3 is the end of the line
    workflow.add_edge("auditor", END)

    return workflow.compile()

# 3. Execution Engine
if __name__ == "__main__":
    print("--- Initializing Local Multi-Agent Claims Pipeline ---")

    try:
        history_df, rules_df = load_context_data(base_dir="../dataset")
        print("Successfully loaded datasets into memory.")
    except Exception as e:
        print(f"Error loading datasets: {e}")
        exit()

    app = build_graph()
    
    # Load the full claims dataset (Removed .head(5) to process everything)
    try:
        claims_df = pd.read_csv("../dataset/claims.csv")
    except FileNotFoundError:
        print("Error: Could not find ../dataset/claims.csv")
        exit()
        
    results = []

    print(f"\n--- Processing all {len(claims_df)} Claims for Submission ---")
    
    for index, row in claims_df.iterrows():
        user_id = row['user_id']
        claim_obj = row['claim_object']
        raw_image_str = str(row['image_paths'])
        raw_images = raw_image_str.split(';')
        
        print(f"[{index + 1}/{len(claims_df)}] Processing User: {user_id} | Object: {claim_obj}")
        
        processed_image_paths = []
        base64_images = []
        
        for img_name in raw_images:
            img_name = img_name.strip()
            if not img_name:
                continue
            
            processed_image_paths.append(img_name)
            
            # The utility handles absolute paths safely
            b64_img = encode_and_resize_image(img_name)
            if b64_img:
                base64_images.append(b64_img)
        
        # Look up user history safely
        user_history = history_df.loc[user_id].to_dict() if user_id in history_df.index else {"history_flags": "none"}
        
        initial_state = {
            "user_id": user_id,
            "image_paths": processed_image_paths,
            "base64_images": base64_images,
            "user_claim": row['user_claim'],
            "claim_object": claim_obj,
            "evidence_rules": get_evidence_rule(rules_df, claim_obj),
            "user_history_summary": user_history
        }
        
        # Invoke the pipeline
        try:
            final_state = app.invoke(initial_state)
            
            # Format lists to semicolon-separated strings to meet the exact requirements
            risk_flags_str = ";".join(final_state.get('risk_flags', ['none']))
            supp_images_str = ";".join(final_state.get('supporting_image_ids', []))
            if not supp_images_str:
                supp_images_str = "none"

            # Build the exact required output row
            results.append({
                "user_id": user_id,
                "image_paths": raw_image_str,
                "user_claim": row['user_claim'],
                "claim_object": claim_obj,
                "evidence_standard_met": final_state.get('evidence_standard_met', False),
                "evidence_standard_met_reason": final_state.get('evidence_standard_met_reason', 'Processing error'),
                "risk_flags": risk_flags_str,
                "issue_type": final_state.get('issue_type', 'unknown'),
                "object_part": final_state.get('object_part', 'unknown'),
                "claim_status": final_state.get('claim_status', 'not_enough_information'),
                "claim_status_justification": final_state.get('claim_status_justification', 'Processing error'),
                "supporting_image_ids": supp_images_str,
                "valid_image": final_state.get('valid_image', False),
                "severity": final_state.get('severity', 'unknown')
            })
            
        except Exception as e:
            print(f"    [!] Pipeline failed for {user_id}: {e}")

    # Save to output.csv
    print("\n--- Generating output.csv ---")
    output_df = pd.DataFrame(results)
    output_df.to_csv("output.csv", index=False)
    print("Success! output.csv is ready for submission.")