# ♻️ EcoSort

Point a laptop camera at one waste item → **🌱 Biodegradable** or **🧱 Non-biodegradable**, plus the material (organic, paper, cardboard, plastic, glass, metal) as a bonus.

```
ecosort/
├── EcoSort_Training.ipynb   ← runs on Google Colab (data → training → results → export)
├── PROPOSAL_UPDATES.md      ← corrected proposal sections for the final report
├── PROJECT_LOG.md           ← what was done, when, and what's next
└── app/
    ├── app.py               ← camera-only Streamlit demo, runs on the laptop
    ├── requirements.txt
    ├── .venv/               ← Python virtual environment (already created on this laptop)
    └── model/               ← ecosort.tflite + labels.json
```

**No API keys, no .env, no Kaggle login.** The data comes from public Hugging Face datasets.

## How the pieces fit together
```
 Google Colab (free GPU, in the browser)        Your laptop
 ┌──────────────────────────────┐               ┌──────────────────────────────┐
 │ EcoSort_Training.ipynb       │  download     │ app/model/ecosort.tflite     │
 │  data → train → evaluate     │ ───────────►  │ app/app.py (Streamlit)       │
 │  → ecosort_model.zip         │  zip file     │  laptop camera → prediction  │
 └──────────────────────────────┘               └──────────────────────────────┘
```
- **Training happens only on Colab.** The laptop never trains anything.
- **The app runs on the laptop** and only does predictions (a few milliseconds per photo), with no internet needed.
- You don't need to "post" anything to Streamlit. `streamlit run` starts a small local website at http://localhost:8501.

> **Opening the notebook on the laptop shows raw text/JSON?** That's normal: `.ipynb` is a JSON file, and the laptop has no Jupyter. You don't need it. Open the file in Colab.

## Step 1: Train on Colab (about 15–25 min)
1. Go to https://colab.research.google.com → **File → Upload notebook** → choose `EcoSort_Training.ipynb`.
2. **Runtime → Change runtime type → T4 GPU → Save**.
3. **Runtime → Run all**. Watch the cells run; results and charts appear under each cell.
4. At the end, the browser downloads **`ecosort_model.zip`**. If it doesn't, open the Files panel (📁 on the left) and download `ecosort_model.zip` from there.
5. *(Optional)* Before running, upload `local_test.zip` with your own photos (see section 10 of the notebook) to get the real-world score.

Save a copy with results for the report: **File → Save a copy in Drive**, or **File → Download → .ipynb**.

## Step 2: Put the model into the app
Unzip `ecosort_model.zip` and copy **`ecosort.tflite`** and **`labels.json`** into `app/model/`, replacing what's there.
> Right now `app/model/` holds an **untrained placeholder** so the app can be tried. It shows a yellow warning and its predictions are random. The warning disappears once you put in the real model.

## Step 3: Run the app on the laptop
```bash
cd ~/Desktop/subbu-didi/ecosort/app
source .venv/bin/activate          # Windows: .venv\Scripts\activate
streamlit run app.py
```
Open http://localhost:8501 **in Chrome** (Brave's Shields block the app and leave it stuck loading) → allow the camera → show one item → **Take photo**. Stop with `Ctrl+C`.

On a **new computer**, create the virtual environment once first:
```bash
cd ecosort/app
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # small: streamlit + LiteRT, no TensorFlow
```

## How the main answer is computed
The CNN predicts 6 materials. The main answer is computed from them:
`P(biodegradable) = P(organic) + P(paper) + P(cardboard)`. If that probability is between 35% and 65%, the app says **"Not sure"** instead of guessing.

## Data
| Source | Used for |
|---|---|
| TrashNet: Thung & Yang (2016), via `kuchidareo/small_trashnet` | paper, cardboard, plastic, glass, metal |
| Garbage Classification (12 classes), via `NeoAivara/Waste_Classification_data` | organic ("biological"), plus more of the 5 classes above |

At most 1,000 images per class are used. Exact and near-duplicate images are removed, then the data is split 70/15/15 (stratified).

## Model
MobileNetV2 (ImageNet weights) with a new head: GAP → Dropout → Dense 256 → Dropout → Softmax(6).
Stage 1 trains the head only (Adam 1e-3). Stage 2 fine-tunes from `block_13_expand` upward (Adam 1e-5, BatchNorm frozen). Both stages use early stopping and class weights.

## Troubleshooting
| Problem | Fix |
|---|---|
| Page shows only grey loading skeletons | The tab lost its connection (e.g. opened before the server finished starting, or kept open from an earlier run). Hard-refresh with `Ctrl+Shift+R`, use exactly http://localhost:8501, or try another browser or a private window. Ad-blockers / Brave Shields can block Streamlit's WebSocket, so turn them off for localhost. |
| Camera doesn't show | Allow camera access in the browser (lock icon in the address bar). Close other apps using the webcam (Zoom, Meet). |
| `streamlit: command not found` | Activate the venv first: `source .venv/bin/activate` |
| "Model not found" | `app/model/` must contain `ecosort.tflite` **and** `labels.json` |
| Colab says no GPU | Runtime → Change runtime type → T4 GPU. If none is free, try again later; on CPU it takes about 1 hour. |
| Predictions are random | You're still on the placeholder model (yellow warning). Use the model from Colab. |
