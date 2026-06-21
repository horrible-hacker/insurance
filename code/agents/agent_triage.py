from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage

# Relative imports since schemas and state are one folder up
from schemas import TriageOutput
from state import ClaimState

def run_triage_agent(state: ClaimState) -> dict:
    """
    Agent 1: Triage Desk.
    Evaluates image quality and adherence to minimum evidence rules.
    """
    # --- NEW DEBUG PRINT ---
    num_images = len(state.get("base64_images", []))
    print(f"--> [Agent 1] Triaging claim for user {state['user_id']} | Images received: {num_images}")

    # Bind the schema to the vision model
    llm = ChatOllama(model="qwen2.5vl:3b", temperature=0.0).with_structured_output(TriageOutput)    
    # 1. Prepare the text instructions
    prompt_text = (
        f"You are a basic Image Quality Checker. \n"
        f"Your ONLY job is to confirm if you can see the object ({state['claim_object']}) in the photos.\n\n"
        f"CRITICAL INSTRUCTIONS:\n"
        f"If the photo is NOT completely black or heavily blurred, you MUST output:\n"
        f"1. valid_image: True\n"
        f"2. evidence_standard_met: True\n"
        f"3. evidence_standard_met_reason: 'Clear image passed to adjuster.'\n\n"
        f"Valid images could be car, laptop or package"
    )
    
    # 2. Assemble the multi-modal message payload
    message_content = [{"type": "text", "text": prompt_text}]
    
    # Attach all base64-encoded images passed into the state
    if state.get("base64_images"):
        for img_b64 in state["base64_images"]:
            message_content.append({
                "type": "image_url",
                "image_url": f"data:image/jpeg;base64,{img_b64}"
            })
            
    message = HumanMessage(content=message_content)
    
    # 3. Invoke the model and enforce the schema
    # 4. Execute the analysis
    try:
        response = llm.invoke([message])
        
        # --- NEW: CHAIN OF THOUGHT LOGGING ---
        print(f"\n    [🧠 Agent 1: Triage Thoughts]")
        print(f"    | Context Seen : {num_images} image(s) claiming to show a '{state['claim_object']}'.")
        print(f"    | Decision     : Image Valid? {response.valid_image} | Standards Met? {response.evidence_standard_met}")
        print(f"    | Reasoning    : {response.evidence_standard_met_reason}")
        print(f"    --------------------------------------------------")
        
        return {
            "valid_image": response.valid_image,
            "evidence_standard_met": response.evidence_standard_met,
            "evidence_standard_met_reason": response.evidence_standard_met_reason
        }
    except Exception as e:
        print(f"    [!] Triage Error: {e}")
        return {
            "valid_image": False,
            "evidence_standard_met": False,
            "evidence_standard_met_reason": f"Automated system failed to parse visual evidence: {e}"
        }