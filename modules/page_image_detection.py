"""
Page: page_image_detection.py
Purpose: OpenCV-based crop disease detection from uploaded leaf images.
"""

import streamlit as st
import numpy as np
from PIL import Image
from modules.image_detection import analyse_crop_image


def show() -> None:
    st.title("📷 Image Disease Detection")
    st.markdown(
        "Upload a photo of a crop leaf. "
        "The system uses **OpenCV** image processing to extract visual features "
        "(colour distribution, edge density, spot count) and predict the most likely disease."
    )
    st.markdown("---")

    # Upload widget
    uploaded = st.file_uploader(
        "📁 Upload a leaf / crop image (JPG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded is None:
        st.info("👆 Please upload an image to get started.")
        _show_sample_info()
        return

    # Load and display original image
    pil_img = Image.open(uploaded).convert("RGB")

    col_orig, col_info = st.columns([1, 1])
    with col_orig:
        st.image(pil_img, caption="📸 Uploaded Image", use_column_width=True)

    with st.spinner("🔬 Analysing image with OpenCV…"):
        result = analyse_crop_image(pil_img)

    disease    = result["disease"]
    confidence = result["confidence"]
    treatment  = result["treatment"]
    grayscale  = result["grayscale"]
    edges      = result["edges"]
    features   = result["features"]

    with col_info:
        st.subheader("📊 Extracted Visual Features")
        feat_df_data = {
            "Feature"    : list(features.keys()),
            "Value"      : [str(v) for v in features.values()],
        }
        import pandas as pd
        st.dataframe(pd.DataFrame(feat_df_data), use_container_width=True, hide_index=True)

    st.markdown("---")

    # ── Processed Image Views ────────────────────────────────────────────────
    st.subheader("🖼️ OpenCV Processing Steps")
    col_gray, col_edge = st.columns(2)
    with col_gray:
        st.image(grayscale, caption="Grayscale Conversion", use_column_width=True,
                 clamp=True, channels="GRAY")
    with col_edge:
        st.image(edges, caption="Canny Edge Detection (Spot Proxy)", use_column_width=True,
                 clamp=True, channels="GRAY")

    st.markdown("---")

    # ── Prediction Result ────────────────────────────────────────────────────
    st.subheader("🎯 Disease Prediction")

    col_pred, col_treat = st.columns([1, 2])
    with col_pred:
        if disease == "Healthy":
            st.success(f"## 🟢 {disease}")
        else:
            st.error(f"## 🔴 {disease}")
        st.metric("Confidence", f"{confidence:.1f}%")
        st.progress(int(confidence))
        st.caption(treatment["description"])

    with col_treat:
        st.markdown("### 💊 Treatment & Prevention Plan")
        st.markdown(f"**🌿 Fertilizer Recommendation:**  \n{treatment['fertilizer']}")
        st.markdown(f"**💉 Treatment:**  \n{treatment['treatment']}")
        st.markdown(f"**🛡️ Prevention:**  \n{treatment['prevention']}")

    st.markdown("---")

    # ── Download Report ──────────────────────────────────────────────────────
    import pandas as pd
    report = pd.DataFrame([{
        "Predicted_Disease"  : disease,
        "Confidence_%"       : confidence,
        "Description"        : treatment["description"],
        "Fertilizer"         : treatment["fertilizer"],
        "Treatment"          : treatment["treatment"],
        "Prevention"         : treatment["prevention"],
        **features,
    }])
    st.download_button(
        "⬇️ Download Detection Report (CSV)",
        data=report.to_csv(index=False).encode(),
        file_name="image_detection_report.csv",
        mime="text/csv",
    )


def _show_sample_info():
    """Show guidance about what kind of images to upload."""
    st.markdown("---")
    st.subheader("📌 Tips for best results")
    tips = [
        "📸 Use clear, well-lit close-up photos of individual leaves",
        "🌿 Capture the entire leaf in frame (top and bottom surface)",
        "🎯 Focus on areas with visible spots, discolouration, or lesions",
        "📐 Use a plain background if possible for better colour extraction",
        "🌡️ Avoid images taken in harsh direct sunlight (causes overexposure)",
    ]
    for tip in tips:
        st.markdown(f"- {tip}")
    st.markdown("---")
    st.subheader("🦠 Detectable Conditions")
    conditions = {
        "Blight"      : "Dark water-soaked lesions on leaves and stems",
        "Rust"        : "Orange/brown powdery pustules on leaf surface",
        "Mildew"      : "White powdery coating across the leaf",
        "Mosaic Virus": "Irregular light/dark mosaic patterns on leaves",
        "Root Rot"    : "Darkening and wilting (visible at plant base)",
        "Leaf Spot"   : "Circular spots with dark margins on leaf surface",
        "Healthy"     : "Uniform green colouration with no lesions",
    }
    import pandas as pd
    cond_df = pd.DataFrame(
        [{"Condition": k, "Visual Indicator": v} for k, v in conditions.items()]
    )
    st.dataframe(cond_df, use_container_width=True, hide_index=True)
