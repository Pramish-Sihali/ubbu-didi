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

st.set_page_config(page_title="EcoSort", page_icon="🌿", layout="centered")
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,800&family=Instrument+Sans:wght@400;500;600&display=swap');
      :root {--ground:#eef1ee; --ink:#14291f; --muted:#5b6b62; --line:#cfd7d1;
             --bio:#1d7a4a; --nonbio:#33496b; --unsure:#b97a00;}
      .stApp {background: var(--ground);}
      html, body, .stApp, [data-testid="stMarkdownContainer"] {font-family:'Instrument Sans',system-ui,sans-serif; color:var(--ink);}
      header[data-testid="stHeader"], #MainMenu, footer {display:none;}
      .block-container {max-width: 640px; padding-top: 2.2rem; padding-bottom: 3rem;}

      .brand {font-family:'Bricolage Grotesque',sans-serif; font-weight:800; font-size:2.6rem; letter-spacing:-.03em; line-height:1; margin:0;}
      .brand span {color: var(--bio);}
      .lede {color: var(--muted); font-size:1.05rem; margin:.5rem 0 1.4rem; max-width:34ch; line-height:1.45;}

      [data-testid="stCameraInput"] > div {border:2px solid var(--ink); border-radius:6px; background:#fff; overflow:hidden;}
      [data-testid="stCameraInput"] label p {font-weight:600; font-size:.95rem;}
      [data-testid="stCameraInput"] button {border-radius:4px;}

      /* the verdict works like a bin lid: one flat colour, one word */
      .verdict {border-radius:6px; padding:28px 26px 24px; color:#fff; margin:22px 0 14px;
                border-bottom:8px solid rgba(0,0,0,.28); animation: lid .45s cubic-bezier(.2,.9,.3,1);}
      .verdict h1 {font-family:'Bricolage Grotesque',sans-serif; font-weight:800; color:#fff; margin:0; padding:0;
                   font-size:clamp(2rem,8vw,3.1rem); letter-spacing:-.03em; line-height:1;}
      .verdict p {margin:.7rem 0 0; font-size:1.05rem; opacity:.92;}
      .bio {background: var(--bio);}
      .nonbio {background: var(--nonbio);}
      .unsure {background: var(--unsure);}
      @keyframes lid {0% {transform: translateY(-14px) rotateX(18deg); opacity:0} 100% {transform:none; opacity:1}}

      .material {display:flex; align-items:baseline; gap:.7rem; margin:1.1rem 0 .2rem;}
      .material b {font-family:'Bricolage Grotesque',sans-serif; font-size:1.7rem; letter-spacing:-.02em;}
      .material small {color:var(--muted); font-size:.95rem;}
      .tip {border-left:4px solid var(--ink); padding:.2rem 0 .2rem .9rem; margin:.4rem 0 1rem; line-height:1.5; max-width:60ch;}

      .bar {display:grid; grid-template-columns:5.5rem 1fr 3.2rem; gap:.7rem; align-items:center; margin:.35rem 0; font-size:.92rem;}
      .bar i {display:block; height:10px; background:var(--line); border-radius:2px; overflow:hidden;}
      .bar i em {display:block; height:100%;}
      .bar span:last-child {text-align:right; color:var(--muted); font-variant-numeric:tabular-nums;}

      .tally {display:grid; grid-template-columns:repeat(3,1fr); gap:0; border:2px solid var(--ink); border-radius:6px; background:#fff; margin-top:1.6rem;}
      .tally div {padding:14px 16px; border-right:2px solid var(--ink);}
      .tally div:last-child {border-right:0;}
      .tally strong {display:block; font-family:'Bricolage Grotesque',sans-serif; font-size:2rem; line-height:1; font-variant-numeric:tabular-nums;}
      .tally span {font-size:.88rem; color:var(--muted);}
      .tally .t-bio strong {color:var(--bio);} .tally .t-nonbio strong {color:var(--nonbio);} .tally .t-unsure strong {color:var(--unsure);}
      .tally-head {margin:1.6rem 0 -1.2rem; font-weight:600; font-size:.95rem;}

      :focus-visible {outline:3px solid var(--unsure) !important; outline-offset:2px;}
      @media (prefers-reduced-motion: reduce) {.verdict {animation:none;}}
      @media (max-width:480px) {.tally div {padding:12px 10px;} .bar {grid-template-columns:4.6rem 1fr 3rem;}}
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


st.markdown(
    '<p class="brand">Eco<span>Sort</span></p>'
    '<p class="lede">Hold one item up to the camera and take a photo. EcoSort tells you if it will biodegrade and which bin it belongs in.</p>',
    unsafe_allow_html=True,
)

if not (MODEL_DIR / "ecosort.tflite").exists():
    st.error("Model not found. Put `ecosort.tflite` and `labels.json` from the training notebook into the `model/` folder.")
    st.stop()

interp, meta = load_model()
if meta.get("placeholder"):
    st.warning("Placeholder model: untrained, predictions are random. "
               "Replace `model/` with the files from the Colab notebook's `ecosort_model.zip`.")
classes, bio_set = meta["classes"], set(meta["biodegradable"])
bio_mask = np.array([c in bio_set for c in classes], dtype=np.float32)

if "tally" not in st.session_state:
    st.session_state.tally = {"bio": 0, "nonbio": 0, "unsure": 0}

shot = st.camera_input("One item, filling most of the frame, in good light")

if shot is not None:
    probs = predict(interp, Image.open(shot), meta["img_size"])
    p_bio = float(probs @ bio_mask)
    material = classes[int(probs.argmax())]
    group_conf = max(p_bio, 1 - p_bio)

    if group_conf < UNSURE_BELOW:
        kind, title, sub = "unsure", "Not sure", "Try a closer photo with better light, or check your local recycling rules."
    elif p_bio >= 0.5:
        kind, title, sub = "bio", "Biodegradable", f"{p_bio:.0%} confident"
    else:
        kind, title, sub = "nonbio", "Not biodegradable", f"{1 - p_bio:.0%} confident"

    # count each photo only once, even when Streamlit reruns the script
    if st.session_state.get("last_shot") != shot.file_id:
        st.session_state.last_shot = shot.file_id
        st.session_state.tally[kind] += 1

    st.markdown(f'<div class="verdict {kind}"><h1>{title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)
    if kind == "bio" and st.session_state.get("ballooned") != shot.file_id:
        st.session_state.ballooned = shot.file_id
        st.balloons()

    st.markdown(
        f'<div class="material"><b>{material.capitalize()}</b><small>{probs.max():.0%} match</small></div>'
        f'<div class="tip">{TIPS[material]}</div>',
        unsafe_allow_html=True,
    )

    with st.expander("All material scores"):
        rows = ""
        for i in np.argsort(-probs):
            col = "var(--bio)" if classes[i] in bio_set else "var(--nonbio)"
            rows += (f'<div class="bar"><span>{classes[i].capitalize()}</span>'
                     f'<i><em style="width:{probs[i]:.0%};background:{col}"></em></i><span>{probs[i]:.0%}</span></div>')
        st.markdown(rows, unsafe_allow_html=True)

t = st.session_state.tally
st.markdown(
    '<p class="tally-head">This session</p>'
    f'<div class="tally">'
    f'<div class="t-bio"><strong>{t["bio"]}</strong><span>Biodegradable</span></div>'
    f'<div class="t-nonbio"><strong>{t["nonbio"]}</strong><span>Not biodegradable</span></div>'
    f'<div class="t-unsure"><strong>{t["unsure"]}</strong><span>Not sure</span></div>'
    f'</div>',
    unsafe_allow_html=True,
)
