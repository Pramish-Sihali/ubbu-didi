# EcoSort: Project Documentation

## 1. What is EcoSort?
EcoSort is a small app that looks at **one waste item** through a laptop camera and tells you:

1. **Main answer:** is it 🌱 **Biodegradable** or 🧱 **Non-biodegradable**?
2. **Bonus:** what material is it (organic, paper, cardboard, plastic, glass or metal)?
3. **Tip:** how to dispose of it.

If the app is not confident, it says **"Not sure"** instead of guessing.

## 2. Why this project?
Waste is often put in the wrong bin because people don't know what breaks down naturally and what doesn't. A camera that answers this in one click helps people sort waste correctly, which means less landfill and more recycling and composting.

## 3. How it works (big picture)
```
 Google Colab (free GPU)                     Your laptop
 ┌─────────────────────────┐   download     ┌──────────────────────────┐
 │ EcoSort_Training.ipynb  │ ─────────────► │ app/model/ecosort.tflite │
 │ data → train → evaluate │   zip file     │ app/app.py (Streamlit)   │
 └─────────────────────────┘                │ camera → prediction      │
                                            └──────────────────────────┘
```
- **Training** happens only on Google Colab. The laptop never trains.
- **The app** runs on the laptop, works offline, and takes a few milliseconds per photo.
- There is **one app and one command**. There is no separate dashboard or server.

## 4. The answer: how "biodegradable" is decided
The model predicts the probability of 6 materials. The group is computed from them:

| Group | Materials |
|---|---|
| 🌱 Biodegradable | organic, paper, cardboard |
| 🧱 Non-biodegradable | plastic, glass, metal |

`P(biodegradable) = P(organic) + P(paper) + P(cardboard)`

If this probability is between **35% and 65%**, the app shows **"Not sure"**.

## 5. Data
| Source | Used for |
|---|---|
| TrashNet (Thung & Yang, 2016), via Hugging Face `kuchidareo/small_trashnet` | paper, cardboard, plastic, glass, metal |
| Garbage Classification, 12 classes, via Hugging Face `NeoAivara/Waste_Classification_data` | organic (its "biological" class), plus more of the other 5 classes |

Data preparation:
1. Map the original classes to our 6. The three glass colours are merged into glass. TrashNet's "trash" class and the battery, clothes and shoes classes are dropped.
2. Keep at most **1,000 images per class** so the classes are balanced.
3. **Remove exact and near-duplicate images** (perceptual hash). The two datasets overlap, and duplicates would leak test images into training.
4. Split **70% train / 15% validation / 15% test**, stratified.
5. Photos taken by the team can be used as a separate real-world test set.

No API keys, no `.env` and no Kaggle login are needed.

## 6. Model
**MobileNetV2** (pre-trained on ImageNet) with a new head:
`Global Average Pooling → Dropout → Dense 256 → Dropout → Softmax (6)`

Training has two stages:
| Stage | What is trained | Optimizer |
|---|---|---|
| 1 | Only the new head | Adam, learning rate 1e-3 |
| 2 | Fine-tune from layer `block_13_expand` upward (BatchNorm frozen) | Adam, learning rate 1e-5 |

Both stages use early stopping and class weights. Training images are augmented with flips, rotation, zoom, brightness and contrast. Images are center-cropped and resized to 224 × 224.

The trained model is exported to **TensorFlow Lite** (`ecosort.tflite`, about 10 MB). The notebook checks that the TFLite output matches the Keras model.

## 7. The app (`app/app.py`)
Built with **Streamlit**. It uses **LiteRT** (`ai-edge-litert`) to run the model, so full TensorFlow is not needed.

What it shows:
- A colored **verdict card** (green = biodegradable, blue = non-biodegradable, orange = not sure)
- The **material** and its emoji
- A **disposal tip** for that material
- **All 6 scores**
- A **tally** of results for the current session

Settings in `app/.streamlit/config.toml`: headless mode, port 8501, no usage stats.

## 8. How to run it
**One-time setup on a new computer:**
```bash
cd ecosort/app
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Every time:**
```bash
cd ecosort/app
source .venv/bin/activate
streamlit run app.py
```
Open **http://localhost:8501 in Chrome**, allow the camera, show one item and press **Take photo**. Stop with `Ctrl+C`.

The folder `app/model/` must contain both `ecosort.tflite` and `labels.json`.

## 9. How to retrain
1. Open https://colab.research.google.com → **File → Upload notebook** → `EcoSort_Training.ipynb`.
2. **Runtime → Change runtime type → T4 GPU**.
3. **Runtime → Run all** (about 15–25 minutes).
4. Download `ecosort_model.zip`, unzip it, and copy `ecosort.tflite` and `labels.json` into `app/model/`.

The notebook runs these steps: download and map data → remove duplicates → split → augment → train (2 stages) → test metrics → most-confident mistakes → Grad-CAM → optional local-photo test → TFLite export and check.

## 10. Project files
```
ecosort/
├── EcoSort_Training.ipynb   Colab notebook (data → training → results → export)
├── PROJECT_LOG.md           what was done and what's next
├── PROPOSAL_UPDATES.md      corrected proposal sections for the report
├── DOCUMENTATION.md         this file
├── EcoSort.pptx             presentation slides
└── app/
    ├── app.py               Streamlit camera app
    ├── requirements.txt
    └── model/               ecosort.tflite + labels.json
```

## 11. Results so far
| Check | Result |
|---|---|
| Notebook smoke test (small run) | All cells ran; TFLite matched Keras (max difference 0.000001); model size 10.2 MB |
| App quick check on 120 dataset images | Material 91%, biodegradable vs. non-biodegradable 98% |

⚠️ The quick check used images that were probably in the training data, so it is **not** the real score. The **official test-set results** (notebook section 8) and the **real-world photo test** (notebook section 10) are **not recorded yet**. Add them to the table in `PROJECT_LOG.md` and to this section.

## 12. Known problems and fixes
| Problem | Fix |
|---|---|
| Page shows only grey loading boxes | Use **Chrome**. Brave Shields and ad-blockers block Streamlit's connection. Hard-refresh with `Ctrl+Shift+R` and use exactly http://localhost:8501. |
| Camera doesn't show | Allow the camera in the browser; close Zoom, Meet or other apps that use the webcam. |
| `streamlit: command not found` | Run `source .venv/bin/activate` first. |
| "Model not found" | `app/model/` needs both `ecosort.tflite` and `labels.json`. |
| Colab has no GPU | Runtime → Change runtime type → T4 GPU. On CPU, training takes about 1 hour. |

## 13. Limits and future work
- One item per photo; the app does not handle a pile of mixed waste.
- Real-world accuracy (different lighting, backgrounds, phones) is still to be measured.
- Some items are in between (a greasy pizza box, a coated paper cup), and the app can only guess from the material.
- If results are not good enough: add more organic data, train a baseline CNN for comparison, or try a bigger model.

## 14. Timeline (8 weeks)
| Week | Work |
|---|---|
| 1 | Literature review, dataset selection, class mapping |
| 2 | Local photo collection and labeling |
| 3 | Data pipeline, deduplication, training on Colab |
| 4 | Evaluation, error analysis, Grad-CAM |
| 5 | Streamlit camera app |
| 6 | Testing with local photos, improvements |
| 7–8 | Final report, presentation, live demo |

## 15. References
- Thung, G., & Yang, M. (2016). *Classification of trash for recyclability status* (CS229 Project Report). Stanford University. https://github.com/garythung/trashnet
- Sandler et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* CVPR.
- Hugging Face datasets: `kuchidareo/small_trashnet`, `NeoAivara/Waste_Classification_data`.
