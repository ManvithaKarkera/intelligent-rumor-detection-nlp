# Intelligent Rumor Detection Using NLP Techniques with Explainable Multimodal Analysis

An end-to-end, explainable, multilingual, and multimodal rumor detection web application built with **PyTorch**, **Hugging Face Transformers**, **ResNet50**, **LIME**, **Grad-CAM**, and **Gradio**.

🔗 **Live Demo (Hugging Face Spaces):** `<https://huggingface.co/spaces/ManvithaKarkera/rumor-detection-nlp>`  
🤗 **Pre-trained Models (Hugging Face Hub):** [ManvithaKarkera/rumor-detection-models](https://huggingface.co/ManvithaKarkera/rumor-detection-models)

---

## Overview

Unverified rumors and misleading claims spread rapidly across social media, often combining sensational text with manipulated or out-of-context images across multiple languages. This project provides real-time **snapshot verification** (no waiting for retweet cascades) along with transparent, human-readable explanations for every prediction.

### Key Features
- **Multimodal Classification:** Analyzes text-only, image-only, or combined text + image inputs.
- **Multilingual Indic Script Routing:** Automatically detects regional Indic Unicode scripts (Devanagari/Hindi/Marathi, Bengali, Gurmukhi/Punjabi, Gujarati, Odia, Tamil, Telugu, Kannada, and Malayalam) and routes them to a fine-tuned **mBERT** model; English text is routed to a fine-tuned **BERT** model.
- **Dual Explainable AI (XAI):**
  - **LIME (Text):** Highlights word-level contributions pushing the prediction toward **Rumor** (red) or **Non-Rumor** (green), paired with a plain-English summary.
  - **Grad-CAM (Image):** Generates a visual saliency heatmap overlay (JET colormap, 60% original / 40% heatmap) on the final convolutional block (`layer4`) of ResNet50.
- **Domain-Shift & Confidence Safeguard:** Displays a warning whenever prediction confidence falls below **0.65** or when text input is very short (< 4 words), helping flag uncertain or out-of-distribution inputs.
- **Automatic Model Fetching:** Downloads all fine-tuned model weights directly from Hugging Face Hub at startup.

---

## System Architecture

| Modality | Model / Pipeline | Details |
| :--- | :--- | :--- |
| **English Text** | Fine-tuned `BERT` (`BertForSequenceClassification`) | Binary classification (`Non-Rumor` / `Rumor`), max length `128` |
| **Indic Script Text** | Fine-tuned `mBERT` (`BertForSequenceClassification`) | Auto-routed via Unicode script detection across 9 Indic scripts |
| **Image Only** | `ResNet50` (`ImageOnlyRumorDetector`) | 2048 → 256 projection → 128 (`ReLU`, `Dropout 0.3`) → 2 classes |
| **Text + Image** | `BERT` + `ResNet50` (`MultimodalRumorDetector`) | Projects text (768 → 256) and image (2048 → 256), fuses via `[tf, imf, tf * imf]` (768-d) → MLP head (256 → 128 → 2) |
| **Explainability** | `LIME` + `Grad-CAM` | `LIME` (500 samples, top 6 features) + `Grad-CAM` on ResNet50 `layer4[-1]` |

> **Preprocessing:** Images are converted to RGB, resized to `224×224`, and normalized with ImageNet statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).

---

## Datasets Used

The models were trained on **Google Colab** using three public benchmark corpora (binary mapped to **Rumor** / **Non-Rumor**):

| Dataset | Modality & Language | Total Samples | Rumor / Non-Rumor | Split Protocol |
| :--- | :--- | :---: | :---: | :--- |
| **PHEME** | Text (English, 9 breaking events) | 5,802 | 1,972 / 3,830 | Event-holdout 80/20 |
| **IFND** | Text (Indic scripts + English) | 5,684 | 2,752 / 2,932 | Stratified 80/20 |
| **Fakeddit** | Multimodal (English text + image) | 12,500 | 5,980 / 6,520 | Stratified 80/20 |

*Note: Raw datasets are not redistributed in this repository. Please obtain them directly from their original academic sources listed in the References section.*

---

## Experimental Results

### Unimodal Text Benchmarks (Table I — PHEME)
| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| BERT (English) | 86.6% | 84.7% | 77.4% | 80.0% |
| mBERT (Regional Indic) | 85.4% | 82.6% | 75.5% | 78.8% |

### Multimodal & Baseline Comparison (Table II — 5-run mean ± std)
| Architecture | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) |
| :--- | :---: | :---: | :---: | :---: |
| Text Only (BERT) | 80.80 ± 0.42 | 85.40 | 76.20 | 80.50 ± 0.38 |
| Image Only (ResNet50) | 74.20 ± 0.51 | 79.80 | 70.40 | 74.80 ± 0.46 |
| EANN (Wang et al.) | 79.50 ± 0.45 | 82.30 | 78.10 | 80.20 ± 0.41 |
| SAFE (Zhou et al.) | 80.40 ± 0.38 | 83.10 | 79.60 | 81.30 ± 0.35 |
| SpotFake (Singhal et al.) | 81.20 ± 0.40 | 84.70 | 79.60 | 82.10 ± 0.36 |
| **Proposed (Multimodal)** | **83.60 ± 0.35** | **89.60** | **81.70** | **85.45 ± 0.28** |

- **LIME Faithfulness Ablation:** Removing the top 20% most salient tokens reduced rumor prediction confidence by **42.6%**.
- **Confidence Safeguard (`≥ 0.65`):** High-confidence cases (85.8% of test instances) reached **88.2% accuracy** and **89.7% F1**, while routing ambiguous cases (< 0.65, 14.2%) to human review eliminated **31.4%** of potential automated false positives.

---

## Training & Deployment Workflow

1. **Model Training:** Trained using PyTorch and Hugging Face Transformers on **Google Colab** (Python 3.10, AdamW optimizer, learning rate `2e-5`, batch size `32`, cross-entropy loss, 5 epochs).
2. **Model Hosting:** Fine-tuned artifacts (`rumor_model`, `rumor_model_multilingual`, `multimodal_artifacts/best_image_only.pth`, `multimodal_artifacts/best_multimodal_model.pth`) are hosted on Hugging Face Hub at `ManvithaKarkera/rumor-detection-models`.
3. **Web Deployment:** Deployed as an interactive **Gradio** interface on **Hugging Face Spaces** (ZeroGPU via `@spaces.GPU`).

---

## Repository Structure

```text
.
├── app.py              # Gradio web app, model loading, inference, LIME & Grad-CAM
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
```

---

## Run Locally

> **Note:** `app.py` uses `@spaces.GPU` for Hugging Face ZeroGPU. To run locally without Hugging Face Spaces GPU support, either install `spaces` or remove/comment out `import spaces` and the `@spaces.GPU(duration=60)` decorator.

```bash
git clone <your-github-repo-url>
cd <your-repo-folder>
pip install -r requirements.txt
python app.py
```

On first launch, the app automatically downloads model weights from `ManvithaKarkera/rumor-detection-models` (requires internet access).

## Disclaimer

This tool is built for academic and research purposes. Predictions are probabilistic and should not replace professional fact-checking or official verification.
