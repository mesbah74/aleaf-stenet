<div align="center">

# 🍃 ALeaf-STENet

### Hybrid Deep Learning Framework for Apple Leaf Disease Detection & Severity Assessment

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![HuggingFace](https://img.shields.io/badge/Model-HuggingFace-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/Mesbah74/aleaf-stenet-model)

</div>

---

## 📌 Overview

**ALeaf-STENet** (*Advanced Severity Tracking via Ensemble Networks*) is a hybrid deep learning dashboard built for **apple leaf disease classification**, **confidence scoring**, **tissue damage severity percentage assessment**, and **explainable Grad-CAM++ visual diagnosis** using the trained `aleaf_best.pth` checkpoint (`42.8 Million` ensemble parameters).

The model integrates **EfficientNetV2-S** multi-scale spatial texture extractors, **CBAM** (*Convolutional Block Attention Module* — channel & spatial attention calibration), and **Swin Transformer** shifting-window self-attention into dual task heads for pathology classification and continuous severity regression.

---

## ✨ Key Features

- **Hybrid EfficientNetV2-S + CBAM + Swin Transformer Architecture** — Captures both localized lesion textures and global foliage context across `42.8M` parameters.
- **9-Class Apple Pathology Detection** — Classifies *Alternaria leaf spot*, *Brown spot*, *Frogeye leaf spot*, *Grey spot*, *Health*, *Mosaic*, *Powdery mildew*, *Rust*, and *Scab*.
- **Parallel Disease Severity Regression Head** — Maps infected leaf tissue ratios to a direct damage percentage and risk level (*Low / Moderate / High State*).
- **Grad-CAM++ Explainability Maps** — Highlights high-density pathology hotspots directly over the uploaded specimen with target attribution summaries.
- **Actionable Treatment Guidance** — Generates pathogen-specific **Preventive Care**, **Organic Control**, and **Chemical Control** recommendations alongside top-3 class probabilities.
- **Specimen Upload, Camera Capture & Report Export** — Supports real-time specimen upload, camera capture, PDF clinical report generation, and JSON export.

---

## 🎨 Application Screenshots

### Live Specimen Diagnosis & Grad-CAM++ Explainability
| Live Diagnosis & Grad-CAM++ Map | Treatment Plan & Report Export |
|---|---|
| ![Live Diagnosis & Grad-CAM++](screenshots/01_diagnosis_gradcam.png) | ![Treatment Plan & PDF Export](screenshots/03_treatment_report.png) |

### Research Home & Hybrid Swin-T Pipeline
| Research Home & Uploader | 5-Stage Hybrid Architecture Pipeline |
|---|---|
| ![Research Home](screenshots/02_research_home.png) | ![Hybrid Architecture Pipeline](screenshots/04_pipeline_diagram.png) |

| Swin-T Ensemble Overview |
|---|
| ![Swin-T Overview](screenshots/05_architecture_header.png) |

---

## 🧬 Architecture Pipeline

1. **Stage 1 — Input (`224 × 224 RGB`):** Leaf specimen validation and preprocessing.
2. **Stage 2 — EfficientNetV2-S Base:** MBConv & Fused-MBConv multi-scale texture feature extraction (`1280` channels).
3. **Stage 3 — CBAM Attention Block:** Channel Attention + Spatial Attention feature calibration.
4. **Stage 4 — Swin Transformer Base:** Hierarchical shifted-window multi-head self-attention.
5. **Stage 5 — Multi-Task Heads:** Classification head (`9` classes), Severity Regression head (`%` infected area), and Grad-CAM++ attention profiler.

---

## 🧪 Model Output Classes

The application loads the trained `aleaf_best.pth` checkpoint classes directly:

- `Alternaria leaf spot`
- `Brown spot`
- `Frogeye leaf spot`
- `Grey spot`
- `Health`
- `Mosaic`
- `Powdery mildew`
- `Rust`
- `Scab`

Each uploaded or captured specimen returns the **predicted disease class**, **confidence percentage**, **disease severity percentage**, **top class probabilities**, **Grad-CAM++ heatmap**, and **treatment guidance**.

---

## 🚀 Run Locally

**Prerequisites:** Python `3.11`

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

On first launch, if `aleaf_best.pth` is not present beside `app.py`, the app automatically fetches the checkpoint from [Mesbah74/aleaf-stenet-model](https://huggingface.co/Mesbah74/aleaf-stenet-model). To point to a local checkpoint path instead:

```bash
set ALEAF_MODEL_PATH=C:\path\to\aleaf_best.pth
streamlit run app.py
```

---

## ☁️ Streamlit Deployment

Deploy with:
- `app.py` as the main file
- `requirements.txt`
- `runtime.txt`
- `.streamlit/config.toml`
- Trained checkpoint `aleaf_best.pth` (auto-fetched from HuggingFace or provided via `ALEAF_MODEL_PATH`)

---

## 👨‍💻 Author

**Mesbah Uddin Bhuiyan**  
Portfolio: [mesbah74.github.io/Mesbah-](https://mesbah74.github.io/Mesbah-/) · GitHub: [@mesbah74](https://github.com/mesbah74)
