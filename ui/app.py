import streamlit as st
import requests
from PIL import Image
import io, os

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Cattle Breed Recognizer",
    page_icon="🐄",
    layout="centered"
)

st.title("🐄 Cattle & Buffalo Breed Recognition")
st.markdown("Upload a photo of a cattle or buffalo to identify its breed.")

use_openai = st.sidebar.checkbox("Use OpenAI Vision (GPT-4o)", value=True)
st.sidebar.markdown("### Supported Breeds")
breeds = ["Gir", "Murrah Buffalo", "Sahiwal",
          "Nili Ravi", "Tharparkar", "Surti Buffalo"]
for b in breeds:
    st.sidebar.markdown(f"- {b}")

uploaded = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded:
    col1, col2 = st.columns(2)

    with col1:
        st.image(uploaded, caption="Uploaded Image", use_column_width=True)

    with col2:
        if st.button("🔍 Identify Breed", type="primary"):
            with st.spinner("Analyzing image..."):
                try:
                    resp = requests.post(
                        f"{API_URL}/predict",
                        files={"file": (uploaded.name,
                                        uploaded.getvalue(),
                                        uploaded.type)},
                        params={"use_openai": use_openai},
                        timeout=60
                    )
                    data = resp.json()

                    if data.get("status") == "success":
                        breed = data["breed"].replace("_", " ").title()
                        conf  = data["confidence"] * 100

                        st.success(f"**{breed}**")
                        st.metric("Confidence", f"{conf:.1f}%")

                        if data.get("openai", {}).get("breed") != "unknown":
                            st.info(
                                f"🤖 GPT-4o: **{data['openai']['breed']}**\n\n"
                                f"{data['openai'].get('reason', '')}"
                            )

                        st.markdown("### All Breed Scores")
                        scores = data["all_scores"]
                        for b, s in sorted(scores.items(),
                                           key=lambda x: x[1],
                                           reverse=True):
                            st.progress(
                                float(s),
                                text=f"{b.replace('_',' ').title()} — {s*100:.1f}%"
                            )
                    else:
                        st.error("Prediction failed. Please try again.")

                except requests.exceptions.ConnectionError:
                    st.error("Cannot connect to API. Make sure FastAPI is running.")
                except Exception as e:
                    st.error(f"Error: {str(e)}")