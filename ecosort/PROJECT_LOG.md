# EcoSort: Project Log

## 2026-12-06: Setup and first build

**Decisions**
- Main goal changed to **biodegradable vs. non-biodegradable**; the material (6 classes) is an add-on.
  - Biodegradable: organic, paper, cardboard. Non-biodegradable: plastic, glass, metal.
  - One CNN predicts the material; the group is the sum of the material probabilities.
- Model: **MobileNetV2 transfer learning only** for now. A from-scratch baseline or a bigger model only if the results aren't good enough.
- Training on **Google Colab** only; the laptop just runs the demo.
- Demo: **camera-only Streamlit app**, running locally on the laptop.
- No APIs, no keys.

**Research**
- Looked at existing projects for reference and for "related work": garythung/trashnet (the dataset), TechnoBear212/trashnet-transfer-learning (closest method, good write-up), dani8946/SmartWasteClassifier (Streamlit, 74% acc.), sengtha/iany-waste-v1 (in-browser camera model with an organic class).
- Data chosen from public Hugging Face datasets (no login): `kuchidareo/small_trashnet` (TrashNet, 2,527 images) and `NeoAivara/Waste_Classification_data` (12 classes, 15,515 images, includes "biological").

**Built**
- `EcoSort_Training.ipynb`: data download and mapping → near-duplicate removal → 70/15/15 split → augmentation → MobileNetV2 two-stage training → test metrics (group + material) → most-confident mistakes → Grad-CAM → optional local photo test → TFLite export with a check against Keras.
- `app/app.py`: camera-only Streamlit app with a verdict card, material, disposal tip, all scores, a "not sure" threshold (65%) and a session tally.
- `PROPOSAL_UPDATES.md`: corrected proposal sections (class list, TrashNet citation, split, timeline, deduplication).
- `app/.venv`: Python 3.14 virtual environment with streamlit 1.68.0, ai-edge-litert 2.4.1, numpy 2.5.5, pillow 13.0.0.

**Tested**
- Notebook smoke test (20 images/class, 1 epoch, CPU, Python 3.12 + TensorFlow): all cells ran; class mapping correct; TFLite output matched Keras (max difference 0.000001); TFLite model 10.2 MB.
- App: starts without errors; LiteRT inference works on the laptop (Python 3.14); server health check OK.
- Not tested yet: the full Colab training run (accuracy unknown), and taking a photo with the real webcam.

- Added `app/.streamlit/config.toml` (headless, port 8501, no usage stats). This skips Streamlit's first-run email prompt, which had blocked the first launch.
- App started locally at http://localhost:8501; the page renders with no errors and shows the placeholder warning.

- Issue: in **Brave** the app showed only grey loading skeletons; it works in **Chrome**. Brave Shields blocks Streamlit's live connection. For the demo, use Chrome, or turn Shields off for localhost.

**Current state**
- Full Colab training done; `ecosort_model.zip` downloaded and unzipped to `subbu-didi/ecosort_model/`.
- Trained `ecosort.tflite` (10.2 MB) + `labels.json` copied into `app/model/`, replacing the placeholder. The app restarted with no errors and no warning.
- Quick check of the app's model on 120 dataset images: material 91%, bio/non-bio 98%. These images were probably in the training data, so this is **not** the real score; the real score is notebook section 8.

**Next**
1. ~~Run the notebook on Colab and install the model~~ ✅
2. Record the test results here (group accuracy, material accuracy, weakest classes).
3. Take local photos for the real-world test (`local_test.zip`, notebook section 10).
4. Decide if the results are good enough; if not: more organic data, a baseline CNN, or a bigger model.

## Results
| Date | Model | Group accuracy (test) | Material accuracy (test) | Local photos | Notes |
|---|---|---|---|---|---|
| — | MobileNetV2 v1 | — | — | — | pending Colab run |
