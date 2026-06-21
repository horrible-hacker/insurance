from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage

# Relative imports for schemas and state
from schemas import VisualAnalysisOutput
from state import ClaimState

def run_adjuster_agent(state: ClaimState) -> dict:
    """
    Agent 2: Visual Adjuster.
    Identifies the exact issue_type and object_part based strictly on allowed taxonomies.
    """
    print(f"--> [Agent 2] Inspecting visual damage for user {state['user_id']}...")

    # Bind the schema to the vision model
    llm = ChatOllama(model="qwen2.5vl:3b", temperature=0.0).with_structured_output(VisualAnalysisOutput)    
    
    # 1. Define strict taxonomies so the prompt knows what to look for
    taxonomies = {
        "car": "front_bumper, rear_bumper, door, hood, windshield, side_mirror, headlight, taillight, fender, quarter_panel, body, unknown",
        "laptop": "screen, keyboard, trackpad, hinge, lid, corner, port, base, body, unknown",
        "package": "box, package_corner, package_side, seal, label, contents, item, unknown"
    }
    
    # Get the allowed parts for this specific claim
    allowed_parts = taxonomies.get(state['claim_object'].lower(), "unknown")
    
    # 2. Prepare the prompt
    prompt_text = (
        f"You are an expert visual damage appraiser.\n"
        f"User claims the following happened: '{state['user_claim']}'\n"
        f"Object Type: {state['claim_object']}\n\n"
        f"Inspect the images. Identify the issue type and the specific damaged part.\n"
        f"CRITICAL: The object_part MUST be chosen exactly from this list: {allowed_parts}.\n"
    )
    
    # 3. Assemble multi-modal payload
    message_content = [{"type": "text", "text": prompt_text}]
    if state.get("base64_images"):
        for img_b64 in state["base64_images"]:
            message_content.append({
                "type": "image_url",
                "image_url": f"data:image/jpeg;base64,{img_b64}"
            })
            
    message = HumanMessage(content=message_content)
    
    # 4. Execute the analysis
    # 4. Execute the analysis
    try:
        response = llm.invoke([message])
        
        # --- NEW: CHAIN OF THOUGHT LOGGING ---
        print(f"\n    [🔍 Agent 2: Adjuster Thoughts]")
        print(f"    | Context Seen : Looking for damage on a '{state['claim_object']}'.")
        print(f"    | Taxonomy     : Allowed parts were: {allowed_parts}")
        print(f"    | Findings     : Found a '{response.issue_type}' on the '{response.object_part}'.")
        print(f"    --------------------------------------------------")
        
        return {
            "issue_type": response.issue_type,
            "object_part": response.object_part,
            "supporting_image_ids": response.supporting_image_ids
        }
    except Exception as e:
        print(f"    [!] Adjuster Error: {e}")
        return {
            "issue_type": "unknown",
            "object_part": "unknown",
            "supporting_image_ids": []
        }