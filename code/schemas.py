from pydantic import BaseModel, Field
from typing import Literal, List

class TriageOutput(BaseModel):
    valid_image: bool = Field(description="False if all images are unreadable, completely blurry, missing, or corrupted.")
    evidence_standard_met: bool = Field(description="True if the image(s) meet the minimum evidence checklist required for this object.")
    evidence_standard_met_reason: str = Field(description="A single concise sentence explaining why the evidence standard was or was not met.")

class VisualAnalysisOutput(BaseModel):
    issue_type: Literal[
        'dent', 'scratch', 'crack', 'glass_shatter', 'broken_part', 
        'missing_part', 'torn_packaging', 'crushed_packaging', 
        'water_damage', 'stain', 'none', 'unknown'
    ]
    object_part: str = Field(description="The exact part name matched from the allowed taxonomy. If it cannot be determined, use 'unknown'.")
    supporting_image_ids: List[str] = Field(description="List of raw image file basenames (e.g., ['img_1']) that prove this issue exists.")

class AuditorOutput(BaseModel):
    claim_status: Literal['supported', 'contradicted', 'not_enough_information']
    claim_status_justification: str = Field(description="Concise, factual reasoning completely grounded in the visual evidence and conversation details.")
    risk_flags: List[str] = Field(description="List of risk flags (e.g. 'user_history_risk', 'blurry_image', 'none').")
    severity: Literal['none', 'low', 'medium', 'high', 'unknown']