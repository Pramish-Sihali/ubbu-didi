"""EcoSort: camera-only demo. Point the laptop camera at one waste item and take a photo.

Run:  streamlit run app.py
Needs model/ecosort.tflite and model/labels.json (download them from the training notebook).
"""
import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

MODEL_DIR = Path(__file__).parent / "model"
UNSURE_BELOW = 0.65  # if the bio/non-bio confidence is lower than this, say "not sure"

TIPS = {
    "organic": "Compost bin / green bin. Food scraps and leaves break down in weeks.",
    "paper": "Paper recycling. Keep it dry and clean; greasy or wet paper goes to compost.",
    "cardboard": "Flatten it and put it in paper/cardboard recycling. Greasy pizza boxes go to compost.",
    "plastic": "Rinse it and put it in plastic recycling. Plastic can take hundreds of years to break down.",
    "glass": "Glass recycling. Don't break it; remove the lids.",
    "metal": "Metal recycling. Rinse cans; aluminium is recyclable again and again.",
}
EMOJI = {"organic": "🍌", "paper": "📄", "cardboard": "📦", "plastic": "🧴", "glass": "🍾", "metal": "🥫"}

st.set_page_config(page_title="EcoSort", page_icon="♻️", layout="centered")
st.markdown(
    """
    <style>
      .verdict {border-radius: 18px; padding: 26px 20px; text-align: center; color: white; margin: 8px 0 18px;}
      .verdict h1 {color: white; margin: 0; font-size: 2.4rem;}
      .verdict p {margin: 6px 0 0; font-size: 1.1rem; opacity: .95;}
      .bio {background: linear-gradient(135deg, #2e7d32, #66bb6a);}
      .nonbio {background: linear-gradient(135deg, #37474f, #5c6bc0);}
      .unsure {background: linear-gradient(135deg, #ef6c00, #ffb300);}
      @keyframes pop {0% {transform: scale(.85); opacity: 0} 100% {transform: scale(1); opacity: 1}}
      .verdict {animation: pop .35s ease-out;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    meta = json.loads((MODEL_DIR / "labels.json").read_text())
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:  # fall back to full TensorFlow if it happens to be installed
        from tensorflow.lite import Interpreter
    interp = Interpreter(model_path=str(MODEL_DIR / "ecosort.tflite"))
    interp.allocate_tensors()
    return interp, meta


def predict(interp, img: Image.Image, size: int) -> np.ndarray:
    # same preprocessing as training: square center-crop, resize, raw 0..255 pixels
    img = ImageOps.exif_transpose(img).convert("RGB")
    img = ImageOps.fit(img, (size, size), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32)[None]
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    interp.set_tensor(inp["index"], x)
    interp.invoke()
    return interp.get_tensor(out["index"])[0]


st.title("♻️ EcoSort")
st.caption("Show one waste item to the camera and take a photo. EcoSort tells you if it's biodegradable.")

if not (MODEL_DIR / "ecosort.tflite").exists():
    st.error("Model not found. Put `ecosort.tflite` and `labels.json` from the training notebook into the `model/` folder.")
    st.stop()

interp, meta = load_model()
if meta.get("placeholder"):
    st.warning("⚠️ PLACEHOLDER MODEL: untrained, predictions are random. "
               "Replace `model/` with the files from the Colab notebook's `ecosort_model.zip`.")
classes, bio_set = meta["classes"], set(meta["biodegradable"])
bio_mask = np.array([c in bio_set for c in classes], dtype=np.float32)

if "tally" not in st.session_state:
    st.session_state.tally = {"bio": 0, "nonbio": 0, "unsure": 0}

shot = st.camera_input("📸 One item, filling most of the frame, in good light")

if shot is not None:
    probs = predict(interp, Image.open(shot), meta["img_size"])
    p_bio = float(probs @ bio_mask)
    material = classes[int(probs.argmax())]
    group_conf = max(p_bio, 1 - p_bio)

    if group_conf < UNSURE_BELOW:
        kind, title, sub = "unsure", "🤔 Not sure", "Try a closer photo with better light, or check your local recycling rules."
    elif p_bio >= 0.5:
        kind, title, sub = "bio", "🌱 BIODEGRADABLE", f"{p_bio:.0%} confident"
    else:
        kind, title, sub = "nonbio", "🧱 NON-BIODEGRADABLE", f"{1 - p_bio:.0%} confident"

    # count each photo only once, even when Streamlit reruns the script
    if st.session_state.get("last_shot") != shot.file_id:
        st.session_state.last_shot = shot.file_id
        st.session_state.tally[kind] += 1

    st.markdown(f'<div class="verdict {kind}"><h1>{title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)
    if kind == "bio" and st.session_state.get("ballooned") != shot.file_id:
        st.session_state.ballooned = shot.file_id
        st.balloons()

    st.subheader(f"Material: {EMOJI[material]} {material.capitalize()} ({probs.max():.0%})")
    st.info(TIPS[material])

    with st.expander("See all material scores"):
        for i in np.argsort(-probs):
            tag = "🌱" if classes[i] in bio_set else "🧱"
            st.progress(float(probs[i]), text=f"{tag} {classes[i]}: {probs[i]:.1%}")

t = st.session_state.tally
st.divider()
c1, c2, c3 = st.columns(3)
c1.metric("🌱 Biodegradable", t["bio"])
c2.metric("🧱 Non-biodegradable", t["nonbio"])
c3.metric("🤔 Not sure", t["unsure"])
