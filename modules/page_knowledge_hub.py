"""
Page: page_knowledge_hub.py
Purpose: Provide a simple dictionary for advanced agricultural terms used in the app.
"""

import streamlit as st

def show() -> None:
    st.title("📚 Agri-Smart Knowledge Hub")
    st.markdown(
        "Welcome to your agricultural translator! Here, we explain the advanced science "
        "behind our AI models in **simple, everyday language**."
    )
    st.markdown("---")

    # --- Section: Plant Vital Signs ---
    st.header("🌿 Plant Vital Signs")
    c1, c2 = st.columns(2)
    
    with c1:
        with st.container(border=True):
            st.subheader("🟢 NDVI (Greenness Score)")
            st.markdown(
                "**What is it?** A number that shows how 'green' and active a plant's photosynthesis is using light sensors.\n\n"
                "**Simple Analogy:** Like a pulse check for plants. A high score means the plant is energetic and happy."
            )
            st.info("💡 **Ideal Range:** 0.60 to 0.85")

        with st.container(border=True):
            st.subheader("🩸 Chlorophyll (The Blood)")
            st.markdown(
                "**What is it?** The green pigment in leaves that helps the plant turn sunlight into food.\n\n"
                "**Simple Analogy:** It's like the engine in a car. More chlorophyll means the plant can work harder to grow."
            )
            st.info("💡 **Ideal Range:** 40 to 60 SPAD")

    with c2:
        with st.container(border=True):
            st.subheader("📏 Leaf Area Index")
            st.markdown(
                "**What is it?** Measurement of how many layers of leaves cover the ground.\n\n"
                "**Simple Analogy:** Think of leaves as solar panels. More leaf area means more power for the plant!"
            )
            st.info("💡 **Higher is usually better for yield.**")

        with st.container(border=True):
            st.subheader("🐞 Pest Presence & Damage")
            st.markdown(
                "**What is it?** Detection of insects or animals eating the crop.\n\n"
                "**Why it matters:** Even healthy plants can fail if pests destroy the leaves that make food."
            )
            st.warning("⚠️ **Early detection is key!**")

    st.markdown("---")

    # --- Section: Soil & Nutrients ---
    st.header("🧪 Soil & Nutrients (Plant Vitamins)")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("💪 Nitrogen (N)")
        st.markdown(
            "**The Growth Builder.** Helps the plant grow big, strong, and green leaves.\n\n"
            "**Sign of trouble:** If leaves turn yellow and the plant stays small."
        )

    with col2:
        st.subheader("🦴 Phosphorus (P)")
        st.markdown(
            "**The Root Developer.** Helps build a strong foundation and healthy seeds/fruits.\n\n"
            "**Sign of trouble:** Purple-colored leaves or very slow growth."
        )

    with col3:
        st.subheader("🛡️ Potassium (K)")
        st.markdown(
            "**The Immune System.** Helps the plant fight diseases and handle hot or cold weather.\n\n"
            "**Sign of trouble:** Burnt-looking edges on the leaves."
        )

    st.markdown("---")

    # --- Section: Soil Conditions ---
    st.header("🌍 Soil & Environment")
    
    with st.expander("🍯 Soil pH (Sweet vs. Sour Soil)"):
        st.write(
            "**What is it?** A measure of how acidic the soil is.\n\n"
            "- **Acidic (Sour):** Lower than 6.0\n"
            "- **Ideal (Sweet Spot):** 6.0 to 7.5\n"
            "- **Alkaline (Bitter):** Higher than 7.5\n\n"
            "**Why it matters:** If the pH is wrong, the plant can't 'eat' even if there is plenty of fertilizer."
        )

    with st.expander("💧 Soil Moisture & Irrigation"):
        st.write(
            "**Soil Moisture:** Amount of water currently in the dirt.\n"
            "**Irrigation Level:** How well you are watering the field.\n\n"
            "**Balance is key:** Too much water drowns the roots (Root Rot), too little makes the plant wilt."
        )

    st.markdown("---")
    st.subheader("🙋 Common Problems & FAQ")
    
    q_col1, q_col2 = st.columns(2)
    with q_col1:
        st.markdown("**Q: Why are my leaves turning yellow?**")
        st.caption("A: Usually Nitrogen deficiency or over-watering. Check your 'Nutrient Advisor' tab.")
    
    with q_col2:
        st.markdown("**Q: When should I harvest?**")
        st.caption("A: When the 'Growth Stage' reaches 'Harvest' and the 'NDVI' starts to drop naturally.")
