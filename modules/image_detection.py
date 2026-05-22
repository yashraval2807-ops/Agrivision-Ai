"""
Module: image_detection.py
Purpose: Analyse a user-uploaded crop image using OpenCV to detect
         possible disease indicators (colour shifts, edge density, spots)
         and return a predicted disease name with a treatment suggestion.
"""

import cv2
import numpy as np
from PIL import Image


# ─────────────────────────────────────────────────────────────────────────────
# Treatment / Solution Database
# ─────────────────────────────────────────────────────────────────────────────
TREATMENT_DB = {
    "Blight": {
        "description": "Blight causes dark, water-soaked lesions on leaves and stems.",
        "fertilizer" : "Apply Potassium-rich fertilizer (K₂SO₄) to boost immunity.",
        "treatment"  : "Spray Mancozeb (2g/L) or Copper Oxychloride fungicide every 7–10 days.",
        "prevention" : "Ensure proper drainage; remove infected plant debris.",
    },
    "Rust": {
        "description": "Rust appears as orange/brown powdery pustules on leaf surfaces.",
        "fertilizer" : "Increase Nitrogen supply; avoid excessive Phosphorus.",
        "treatment"  : "Apply Propiconazole or Tebuconazole fungicide.",
        "prevention" : "Use rust-resistant cultivars; practice crop rotation.",
    },
    "Mildew": {
        "description": "Powdery white coating on leaves indicating fungal mildew.",
        "fertilizer" : "Reduce Nitrogen; apply Calcium-based foliar spray.",
        "treatment"  : "Spray diluted neem oil (5 ml/L) or Sulphur-based fungicide.",
        "prevention" : "Improve air circulation; avoid overhead irrigation.",
    },
    "Mosaic Virus": {
        "description": "Mosaic pattern of light/dark patches caused by viral infection.",
        "fertilizer" : "Balanced NPK; boost Zinc micronutrients.",
        "treatment"  : "No chemical cure; remove infected plants immediately.",
        "prevention" : "Control aphid vectors; use virus-free certified seeds.",
    },
    "Root Rot": {
        "description": "Roots turn brown/black; plant wilts despite adequate water.",
        "fertilizer" : "Apply Phosphorus-rich fertilizer to encourage root regeneration.",
        "treatment"  : "Drench soil with Carbendazim or Trichoderma biofungicide.",
        "prevention" : "Avoid waterlogging; use raised beds; ensure soil drainage.",
    },
    "Leaf Spot": {
        "description": "Circular brown/yellow spots with darker margins on leaves.",
        "fertilizer" : "Apply micronutrient mix (Zinc + Boron foliar spray).",
        "treatment"  : "Spray Chlorothalonil (2 g/L) or Captan fungicide.",
        "prevention" : "Remove infected leaves; avoid wetting foliage during irrigation.",
    },
    "Healthy": {
        "description": "Crop appears healthy with no visible disease symptoms.",
        "fertilizer" : "Continue regular balanced NPK fertilization schedule.",
        "treatment"  : "No treatment needed. Maintain current crop management practices.",
        "prevention" : "Perform regular scouting; maintain soil health and nutrition.",
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# Image Processing Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def analyse_crop_image(pil_image: Image.Image) -> dict:
    """
    Process a PIL Image and extract disease-relevant visual features,
    then heuristically map them to a probable disease.

    Parameters
    ----------
    pil_image : PIL.Image.Image – Uploaded crop image.

    Returns
    -------
    dict with keys:
        disease      – predicted disease name (str)
        confidence   – heuristic confidence 0–100 (float)
        treatment    – treatment info dict from TREATMENT_DB
        grayscale    – grayscale numpy array
        edges        – edge-detected numpy array
        features     – dict of computed image features
    """
    # Convert PIL → OpenCV BGR
    img_rgb = np.array(pil_image.convert("RGB"))
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    # Resize for consistent feature extraction
    img_resized = cv2.resize(img_bgr, (256, 256))

    # ── Grayscale & Edge Detection ────────────────────────────────────────────
    gray  = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, threshold1=50, threshold2=150)

    # ── Colour Analysis in HSV space ─────────────────────────────────────────
    hsv = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)
    h_channel = hsv[:, :, 0]
    s_channel = hsv[:, :, 1]
    v_channel = hsv[:, :, 2]

    # Pixel fraction for hue ranges (approximate colours)
    total_px   = h_channel.size
    green_mask = ((h_channel >= 35)  & (h_channel <= 85)  & (s_channel > 40))
    yellow_mask= ((h_channel >= 20)  & (h_channel < 35)   & (s_channel > 60))
    brown_mask = ((h_channel >= 5)   & (h_channel < 20)   & (s_channel > 40))
    orange_mask= ((h_channel >= 10)  & (h_channel < 25)   & (s_channel > 80))
    white_mask = (s_channel < 30)    & (v_channel > 200)

    frac_green  = green_mask.sum()  / total_px
    frac_yellow = yellow_mask.sum() / total_px
    frac_brown  = brown_mask.sum()  / total_px
    frac_orange = orange_mask.sum() / total_px
    frac_white  = white_mask.sum()  / total_px

    # ── Edge density (spot proxy) ────────────────────────────────────────────
    edge_density = edges.sum() / (255 * total_px)

    # ── Brightness & Contrast ────────────────────────────────────────────────
    mean_bright = float(v_channel.mean())
    std_bright  = float(v_channel.std())

    # ── Spot Detection via contour counting ──────────────────────────────────
    _, thresh = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    spot_count = sum(1 for c in contours if 20 < cv2.contourArea(c) < 2000)

    features = {
        "frac_green" : round(frac_green, 3),
        "frac_yellow": round(frac_yellow, 3),
        "frac_brown" : round(frac_brown, 3),
        "frac_orange": round(frac_orange, 3),
        "frac_white" : round(frac_white, 3),
        "edge_density": round(edge_density, 4),
        "mean_brightness": round(mean_bright, 1),
        "std_brightness" : round(std_bright, 1),
        "spot_count"     : spot_count,
    }

    # ── Heuristic Disease Mapping ─────────────────────────────────────────────
    probabilities = _calculate_probabilities(features)
    # Sort by probability
    sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
    disease, confidence = sorted_probs[0]

    # ── Generate Stress Heatmap ──────────────────────────────────────────────
    # Create a mask of "bad" pixels (yellow, brown, spots)
    bad_mask = (yellow_mask | brown_mask | orange_mask)
    heatmap  = img_resized.copy()
    heatmap[bad_mask] = (0, 0, 255) # Paint stressed areas RED
    
    # Overlay heat on edges (spots)
    heatmap[edges > 0] = (255, 0, 0) # Paint edges BLUE

    return {
        "disease"       : disease,
        "confidence"    : confidence,
        "probabilities" : probabilities,
        "treatment"     : TREATMENT_DB.get(disease, TREATMENT_DB["Healthy"]),
        "grayscale"     : gray,
        "edges"         : edges,
        "heatmap"       : heatmap,
        "features"      : features,
    }


def _calculate_probabilities(f: dict) -> dict[str, float]:
    """
    Calculate likelihood scores for all diseases based on visual features.
    """
    probs = {}

    # 1. Healthy Score
    probs["Healthy"] = max(10, f["frac_green"] * 100 - f["spot_count"] * 2 - f["frac_yellow"] * 50)
    
    # 2. Blight Score (Brown + Edges)
    probs["Blight"] = min(95, f["frac_brown"] * 150 + f["edge_density"] * 500)
    
    # 3. Rust Score (Orange)
    probs["Rust"] = min(95, f["frac_orange"] * 200 + f["frac_brown"] * 50)
    
    # 4. Mildew Score (White)
    probs["Mildew"] = min(95, f["frac_white"] * 200 + (100 - f["mean_brightness"]) * 0.1)
    
    # 5. Mosaic Virus (Yellow + Texture)
    probs["Mosaic Virus"] = min(95, f["frac_yellow"] * 200 + f["std_brightness"] * 0.4)
    
    # 6. Root Rot (Dark Brown + Low Brightness)
    probs["Root Rot"] = min(95, f["frac_brown"] * 100 + (max(0, 150 - f["mean_brightness"])) * 0.5)
    
    # 7. Leaf Spot (Spot Count)
    probs["Leaf Spot"] = min(95, f["spot_count"] * 4 + f["frac_yellow"] * 100)

    # Normalize roughly to 100 max
    return {k: round(v, 1) for k, v in probs.items()}


def _map_disease(f: dict) -> tuple[str, float]:
    """
    (Legacy) Heuristic decision tree to map visual features to a disease.
    Now replaced by _calculate_probabilities.
    """
    # ... logic already superseded in analyse_crop_image ...
    return "Healthy", 60.0
