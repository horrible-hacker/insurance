import os
import base64
import pandas as pd
from PIL import Image
from io import BytesIO

def load_context_data(base_dir="../dataset"):
    """
    Loads historical user and requirement tracking CSV files into memory 
    indexed for quick lookups.
    """
    history_path = os.path.join(base_dir, "user_history.csv")
    rules_path = os.path.join(base_dir, "evidence_requirements.csv")
    
    # Load dataframes safely
    history_df = pd.read_csv(history_path).set_index("user_id")
    rules_df = pd.read_csv(rules_path)
    
    return history_df, rules_df

def get_evidence_rule(rules_df, claim_object: str) -> str:
    """
    Extracts minimum image evidence constraints from the rules context 
    associated with a specific claim object category.
    """
    subset = rules_df[rules_df['claim_object'].str.lower() == claim_object.lower()]
    if subset.empty:
        return "No specific minimum evidence checklist rule found for this object type."
    
    rules = []
    for _, row in subset.iterrows():
        rules.append(f"- Requirement for '{row['applies_to']}': {row['minimum_image_evidence']}")
    return "\n".join(rules)

def get_absolute_dataset_path(raw_csv_path: str) -> str:
    """Calculates the exact, absolute path on your hard drive."""
    # 1. Get the folder where utils.py lives (the 'code' folder)
    code_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 2. Get the root project folder (one level up)
    project_root = os.path.dirname(code_dir)
    
    # 3. Define the main dataset folder
    dataset_dir = os.path.join(project_root, "dataset")

    # 4. Clean the input path from the CSV
    clean_path = raw_csv_path.strip()
    
    # If the CSV string accidentally includes 'dataset/', strip it to avoid duplicates
    if clean_path.startswith("dataset/"):
        clean_path = clean_path.replace("dataset/", "", 1)
        
    return os.path.join(dataset_dir, clean_path)

def encode_and_resize_image(raw_csv_path: str, max_dim: int = 768) -> str:
    """
    Opens an image, checks for existence using absolute paths, 
    and converts it into a Base64 JPEG string.
    """
    abs_path = get_absolute_dataset_path(raw_csv_path)

    if not os.path.exists(abs_path):
        print(f"    [!] Warning: Image not found at exact path: {abs_path}")
        return None
        
    try:
        with Image.open(abs_path) as img:
            img.thumbnail((max_dim, max_dim))
            buffered = BytesIO()
            img.convert("RGB").save(buffered, format="JPEG", quality=85)
            return base64.b64encode(buffered.getvalue()).decode('utf-8')
    except Exception as e:
        print(f"    [!] Error processing image {abs_path}: {e}")
        return None