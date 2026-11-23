# AquaClear AI – Underwater Image Dehazing Using CNN

[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://streamlit.io/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge)](LICENSE)

> **Bringing Clarity to the Underwater World.**  
> An end-to-end computer vision and deep learning web application that restores low-visibility, color-distorted, and hazy underwater photographs using an advanced Residual U-Net Convolutional Neural Network (CNN).

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Proposed Solution](#proposed-solution)
- [Key Features](#key-features)
- [Model Architecture & Comparison (v2 vs v1)](#model-architecture--comparison-v2-vs-v1)
- [Dataset Description](#dataset-description)
- [Technology Stack](#technology-stack)
- [Application Workflow](#application-workflow)
- [Project Folder Structure](#project-folder-structure)
- [Installation Instructions](#installation-instructions)
- [Local Execution Instructions](#local-execution-instructions)
- [Streamlit Community Cloud Deployment](#streamlit-community-cloud-deployment)
- [Will GitHub Changes Reflect on Deployed Website?](#will-github-changes-reflect-on-the-deployed-website)
- [Model Limitations](#model-limitations)
- [Future Improvements](#future-improvements)
- [License](#license)

---

## Project Overview

**AquaClear AI** is a production-ready web application built with Streamlit and TensorFlow/Keras. It uses a trained deep Convolutional Neural Network to enhance underwater imagery degraded by light absorption, color attenuation, and water turbidity.

The application features **AquaClear v2**, an advanced **Residual U-Net** operating at **$256 \times 256$ resolution** with multi-scale skip connections, while maintaining seamless backward compatibility with the baseline **v1 Autoencoder**.

---

## Problem Statement

Underwater photography faces severe optical physics degradation:
1. **Wavelength-Dependent Light Absorption:** Red light has the longest wavelength and is absorbed within the first 3 to 5 meters of depth, leaving photographs dominated by severe cyan/green hues.
2. **Forward and Backward Scattering:** Suspended marine particles cause Rayleigh and Mie scattering, blurring fine edges and introducing milky turbidity haze.
3. **Loss of Contrast and Dynamic Range:** Light diminishes rapidly with depth, obscuring benthic fauna and reef structures.

---

## Proposed Solution

AquaClear AI restores underwater captures using deep residual learning:
- **Skip Connections:** Concatenates encoder feature maps directly into decoder blocks, preventing loss of fine edges and textures.
- **Residual Formulation ($I_{\text{out}} = I_{\text{in}} + \Delta I$):** The network directly learns the additive color and contrast correction field $\Delta I$, preserving scene identity without distorting clean areas.
- **Composite Perceptual Loss:** Trained with a multi-objective loss combining L1 pixel difference, structural similarity (SSIM), Sobel gradient edge preservation, and color constancy.

---

## Model Architecture & Comparison (v2 vs v1)

| Feature | AquaClear v2 (Active Default) | AquaClear v1 (Baseline) |
|---|---|---|
| **Model File** | `underwater_dehazing_v2.keras` | `underwater_dehazing.keras` |
| **Architecture** | **Residual U-Net** with Skip Connections | Convolutional Autoencoder (Encoder-Decoder) |
| **Inference Resolution** | **$256 \times 256 \times 3$** (4x spatial pixel density) | $128 \times 128 \times 3$ |
| **Formulation** | Residual correction: $I_{\text{in}} + \text{Conv2D}(\Delta I)$ | Direct pixel reconstruction: $\text{Conv2D} \rightarrow \text{Sigmoid}$ |
| **Training Loss** | $\mathcal{L}_{\text{pixel}} + 0.2\,\mathcal{L}_{\text{SSIM}} + 0.05\,\mathcal{L}_{\text{Sobel}} + 0.05\,\mathcal{L}_{\text{color}}$ | Mean Squared Error (MSE) |
| **Edge Fidelity** | High (preserved via skip connections + Sobel loss) | Moderate |
| **Model Size** | ~1.1 MB (266k parameters) | ~2.3 MB |

---

## Key Features

- **Dual-Model Support:** Ships with the high-resolution **v2 Residual U-Net** by default, with an interactive sidebar switcher to test and compare against **v1**.
- **Higher Resolution ($256 \times 256$):** Delivers four times the feature density of the baseline model for sharper output.
- **EXIF Auto-Orientation:** Automatically corrects orientation tags for smartphone and digital camera photos.
- **Side-by-Side Comparison:** Interactive visual inspection of raw inputs versus AI-enhanced visuals.
- **Real-Time Telemetry:** Displays original canvas dimensions, active model name, and exact inference latency without fabricated metrics.
- **Stateful Export:** Streamlit session state ensures that clicking the "Download Enhanced Image" button never clears generated output.
- **Ocean-Themed Modern UI:** Deep ocean palette (`#07162c`), glowing cyan accents (`#00f2fe`), glassmorphism cards, and responsive layout.
- **Self-Contained & CPU Compatible:** No GPU required for inference, zero external API keys.

---

## Dataset Description

Trained on the **UIEB (Underwater Image Enhancement Benchmark)** dataset:
- **890 real-world underwater images** paired with high-quality reference targets evaluated by human observers.
- Covers diverse underwater environments (deep ocean blues, coastal turbid greens, low-light benthic settings).
- Evaluation splits reserved strictly for held-out validation.

---

## Technology Stack

- **Python 3.11**
- **Streamlit** (UI & session state management)
- **TensorFlow / Keras** (CPU inference, compile=False)
- **NumPy** (Array transformations and normalization)
- **Pillow** (Image decoding, EXIF transpose, Lanczos resampling)
- **HTML & Custom CSS** (Glassmorphism ocean design)
- **Git & GitHub** (Version control and continuous deployment)

---

## Project Folder Structure

```text
Underwater-Dehazing/
│
├── .streamlit/
│   └── config.toml                  # Streamlit ocean theme & server configuration
│
├── underwater_dehazing_v2.keras     # AquaClear v2 Residual U-Net model (Default)
├── underwater_dehazing.keras        # AquaClear v1 Autoencoder model
├── training/                        # Training scripts & reproducible Jupyter notebook
│   ├── UIEB_improved.ipynb
│   ├── cell_0.py ... cell_6.py
│   └── build_notebook.py
│
├── app.py                            # Streamlit frontend & interactive comparison
├── utils.py                          # Dual-model loading, preprocessing & postprocessing
├── requirements.txt                  # Production dependencies
├── README.md                         # Project documentation
└── .gitignore                        # Git exclusion rules (tracks both .keras models)
```

---

## Installation Instructions

### 1. Clone the Repository

```bash
git clone https://github.com/Deepak2326/Underwater-Dehazing.git
cd Underwater-Dehazing
```

### 2. Create and Activate Virtual Environment

**Windows:**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Local Execution Instructions

With your virtual environment active, run:

```bash
python -m streamlit run app.py
```

Open your browser at:
```
http://localhost:8501
```

---

## Streamlit Community Cloud Deployment

To deploy on [share.streamlit.io](https://share.streamlit.io/):

1. Commit and push the repository to GitHub:
   ```bash
   git add .
   git commit -m "Adopt AquaClear v2 Residual U-Net"
   git push origin main
   ```
2. Navigate to [share.streamlit.io](https://share.streamlit.io/) and log in with your GitHub account.
3. Select your repository: `Deepak2326/Underwater-Dehazing`.
4. Set Branch: `main`, Main file: `app.py`.
5. Under Advanced settings, ensure Python is set to **3.11**.
6. Click **Deploy!**.

---

## Will GitHub Changes Reflect on the Deployed Website?

**Yes, absolutely!** 

When your app is deployed on **Streamlit Community Cloud**:
1. **Automatic Continuous Deployment (CD):** Streamlit Cloud listens to GitHub webhook events on the selected branch (`main`).
2. **Instant Sync:** Whenever you run `git push origin main`, Streamlit Cloud detects the new commit, pulls the updated files (including `underwater_dehazing_v2.keras`, `app.py`, and `utils.py`), and automatically rebuilds/reloads the app.
3. **Cache Invalidation:** Because the model file path has been updated and the app restarted, `@st.cache_resource` automatically loads the new v2 model.
4. **Manual Trigger (if needed):** In case your app is sleeping or you want to force an immediate reload, go to your deployed URL, click the **Settings / Manage app** menu (three dots in the corner), and select **"Reboot app"** or **"Clear cache"**.

---

## Model Limitations

- **Synthetic Detail Boundary:** The model enhances visibility and color balance at a native $256 \times 256$ grid. While Lanczos resampling restores canvas dimensions, completely lost fine details obscured by thick particulate backscatter cannot be hallucinated.
- **Reference-Free Evaluation:** No synthetic or fabricated PSNR/SSIM scores are displayed in real-time inference because ground-truth reference images do not exist for real-world user uploads.

---

## License

This project is licensed under the [MIT License](LICENSE).

---

**AquaClear AI** | *Powered by Deep Learning & Computer Vision*
