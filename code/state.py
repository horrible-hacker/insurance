from typing import TypedDict, List, Dict, Any

class ClaimState(TypedDict):
    # Core Data Inputs
    user_id: str
    image_paths: List[str]
    base64_images: List[str]  # We will store the optimized images here
    user_claim: str
    claim_object: str
    
    # Pre-fetched CSV Reference Context
    evidence_rules: str
    user_history_summary: Dict[str, Any]
    
    # Step 1: Agent Triage Fields
    valid_image: bool
    evidence_standard_met: bool
    evidence_standard_met_reason: str
    
    # Step 2: Agent Adjuster Fields
    issue_type: str
    object_part: str
    supporting_image_ids: List[str]
    
    # Step 3: Agent Auditor Fields
    claim_status: str
    claim_status_justification: str
    risk_flags: List[str]
    severity: str