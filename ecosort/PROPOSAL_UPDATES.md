# EcoSort: Corrections to the Proposal

These are the corrected versions of the sections that changed or were wrong. Paste them into the final report.

## What changed and why
| Proposal said | Now | Why |
|---|---|---|
| 6 classes; the list differed between sections (cardboard vs. wood) | **Main goal: biodegradable vs. non-biodegradable.** Add-on: 6 materials (organic, paper, cardboard, plastic, glass, metal) | Clearer goal for users. One CNN predicts the materials and the group is computed from them |
| TrashNet credited to Mao et al. (2021) | TrashNet credited to **Thung & Yang (2016)** | Mao et al. only used the dataset |
| TrashNet + Kaggle Garbage Classification | TrashNet + Garbage Classification (12-class) via Hugging Face; TrashNet's "trash" class and the battery/clothes/shoes classes dropped | TrashNet has no organic class; the 12-class set's "biological" class gives us organic. No login needed |
| No duplicate handling | **Near-duplicate removal (perceptual hash)** before splitting | The two datasets overlap, which would leak test images into training |
| Split: "trainings, validation 15%, test 15%" | **70 / 15 / 15 stratified**, own photos as a separate real-world test set | Training share was missing |
| Baseline CNN from scratch + MobileNetV2 | **MobileNetV2 transfer learning first**; a from-scratch baseline is added only if needed | Team decision: one strong model first |
| "When the model is unsure" | App says **"Not sure"** when group confidence < 65% | Makes the ethics safeguard concrete |
| Web application | **Streamlit camera app** running locally on a laptop (TFLite model) | Simple, reliable for a live demo |
| "Up to 12 weeks" but only 8 listed | 8 weeks (see below) | The numbers didn't add up |

## Objectives (corrected)
(a) Build a CNN that classifies an image of a single waste item as **biodegradable or non-biodegradable**, and identifies its material (organic, paper, cardboard, plastic, glass, metal).
(b) Use transfer learning with MobileNetV2 pre-trained on ImageNet, trained in two stages (frozen base, then fine-tuning).
(c) Evaluate on a held-out public test set and on locally collected photos.
(d) Deploy the model in a camera-based Streamlit application that shows the group, the material, a confidence score and disposal advice.

## Data Collection Plan (corrected)
Secondary data comes from TrashNet (Thung & Yang, 2016; 2,527 images, 6 classes) and the 12-class Garbage Classification dataset (15,515 images), both obtained from public Hugging Face mirrors. Classes are mapped to the six project materials: "biological" becomes organic, and the three glass colours are merged into glass. Classes that are not single materials (trash, clothes, shoes, battery) are excluded. Each class is capped at 1,000 images for balance. Exact and near-duplicate images are removed using a perceptual hash before the data is split 70/15/15 (stratified). In addition, the team photographs household and campus waste with different phones, lighting and backgrounds. These local photos are used **only** as a separate real-world test set.

## Data Analysis Plan (corrected)
Images are center-cropped and resized to 224 × 224. The training data is augmented with flips, rotation, zoom, brightness and contrast. MobileNetV2 (ImageNet weights) receives a new head (global average pooling, dropout, a 256-unit dense layer and a 6-way softmax). Stage 1 trains only the head (Adam, learning rate 1e-3). Stage 2 unfreezes the network from `block_13_expand` upward at a learning rate of 1e-5, with BatchNorm frozen. Both stages use early stopping and class weights. The biodegradable probability is the sum of the organic, paper and cardboard probabilities. Evaluation reports accuracy, precision, recall, F1 and confusion matrices for both the group and the material, on the public test set and the local test set. Grad-CAM shows whether the model focuses on the object.

## Project Timeline (corrected, 8 weeks)
| Week | Work |
|---|---|
| 1 | Literature review, dataset selection and class mapping |
| 2 | Local photo collection and labeling (one person labels, another checks) |
| 3 | Data pipeline, deduplication, MobileNetV2 training on Colab |
| 4 | Evaluation, error analysis, Grad-CAM; extra baseline if results need it |
| 5 | Streamlit camera app |
| 6 | Testing with local photos, improvements |
| 7–8 | Final report, presentation, live demo |

## Reference to add
Thung, G., & Yang, M. (2016). *Classification of trash for recyclability status* (CS229 Project Report). Stanford University. https://github.com/garythung/trashnet
