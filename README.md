# AquaClear AI – Underwater Image Dehazing Using CNN

[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://streamlit.io/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge)](LICENSE)

> **Bringing Clarity to the Underwater World.**  
> An end-to-end computer vision and deep learning web application that restores low-visibility, color-distorted, and hazy underwater photographs using an Encoder-Decoder Convolutional Neural Network (CNN).

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Proposed Solution](#proposed-solution)
- [Key Features](#key-features)
- [Technology Stack](#technology-stack)
- [Dataset Description](#dataset-description)
- [Model Architecture & Specifications](#model-architecture--specifications)
- [Application Workflow](#application-workflow)
- [Project Folder Structure](#project-folder-structure)
- [Installation Instructions](#installation-instructions)
- [Local Execution Instructions](#local-execution-instructions)
- [Streamlit Community Cloud Deployment](#streamlit-community-cloud-deployment)
- [Model Limitations](#model-limitations)
- [Future Improvements](#future-improvements)
- [License](#license)

---

## Project Overview

**AquaClear AI** is a production-ready, interactive web application built with Streamlit and TensorFlow/Keras. It uses a trained deep Convolutional Neural Network (CNN) to enhance underwater imagery compromised by light attenuation and water turbidity. The application runs lightweight, CPU-compatible inference with zero dependence on external cloud APIs or proprietary keys, providing users with instant side-by-side visual comparisons and one-click image export.

---

## Problem Statement

Underwater photography presents severe optical challenges caused by the physical properties of the aquatic medium:
1. **Wavelength-Dependent Light Absorption:** Red light has the longest wavelength and is rapidly attenuated within the first 3 to 5 meters of water depth, leaving underwater images dominated by heavy blue and green tints.
2. **Forward and Backward Scattering:** Suspended particles, phytoplankton, and minerals (marine snow) cause Rayleigh and Mie scattering, resulting in low contrast, veil haze, and blurred edges.
3. **Non-Uniform Illumination:** Natural sunlight dims exponentially with depth, creating dark, shadowy regions and inconsistent brightness.

Conventional digital filters and global histogram adjustments frequently amplify noise or introduce unnatural artifacts. A data-driven deep learning approach is required to systematically learn the inverse mapping of underwater optical degradation.

---

## Proposed Solution

AquaClear AI deploys an **Encoder-Decoder Convolutional Neural Network** trained on paired real-world underwater images. The network maps degraded images to clear, color-balanced reference targets by:
- Preserving spatial scene geometry through convolutional feature extraction.
- Mitigating dominant greenish/bluish color casts.
- Enhancing dynamic range and local contrast across obscured underwater scenes.
- Running inference entirely on CPU in fractions of a second, wrapped in an ocean-themed, responsive user interface.

---

## Key Features

- **Single-Click Dehazing:** Fast, automated underwater image enhancement via a trained CNN.
- **Side-by-Side Comparison:** Interactive visual evaluation of the raw input versus the enhanced output.
- **Resolution Preservation:** Automatically stores original image dimensions and rescales the enhanced output back to the original canvas size.
- **Inference Telemetry:** Measures and displays image dimensions and inference latency in real time without fabricated metrics.
- **Direct Export:** Instant download of enhanced images in lossless PNG format.
- **Stateful Interaction:** Streamlit session state prevents UI reset loops when clicking the download button.
- **Ocean-Themed Modern UI:** Glassmorphism card styling, responsive columns, deep ocean palette (`#07162c`), and cyan accents (`#00f2fe`).
- **Defensive Error Handling:** Friendly notifications for missing model weights, corrupted files, unsupported formats, or runtime exceptions.
- **Self-Contained & Private:** No external API keys, zero network telemetry, runs completely on local CPU or hosted servers.

---

## Technology Stack

| Component | Technology | Description |
|---|---|---|
| **Language** | Python 3.11 | Core runtime environment |
| **Web Framework** | Streamlit | Responsive, stateful frontend and application server |
| **Deep Learning** | TensorFlow / Keras | CNN model loading (`compile=False`) and CPU inference |
| **Scientific Computing** | NumPy | Multidimensional array transformations and normalization |
| **Image Processing** | Pillow (PIL) | High-fidelity image decoding, format validation, and resampling |
| **UI Styling** | Custom CSS / HTML | Glassmorphism, ocean gradients, and responsive layouts |
| **Version Control** | Git & GitHub | Source tracking and continuous deployment integration |
| **Cloud Hosting** | Streamlit Community Cloud | Public deployment platform |

---

## Dataset Description

The underlying CNN was trained using the **UIEB (Underwater Image Enhancement Benchmark)** dataset:
- **Composition:** 890 real-world underwater raw images paired with high-quality reference images evaluated by human observers.
- **Diversity:** Captures diverse marine environments, including deep oceanic blues, coastal turbid greens, low-light benthic settings, and coral reefs.
- **Objective:** Supervised pixel-to-pixel reconstruction minimizing Mean Squared Error (MSE) loss between the degraded inputs and clear targets.

---

## Model Architecture & Specifications

The trained model (`underwater_dehazing.keras`) is a symmetric **Convolutional Autoencoder (Encoder-Decoder)**:

```
Input: (128, 128, 3) [Normalized RGB: 0.0 to 1.0]
  │
  ├── [Conv2D + ReLU] ─────────── Extract low-level spatial features
  ├── [MaxPooling2D]  ─────────── Spatial downsampling (64 x 64)
  ├── [Conv2D + ReLU] ─────────── Capture intermediate turbidity features
  ├── [MaxPooling2D]  ─────────── Spatial downsampling (32 x 32)
  ├── [Conv2D + ReLU] ─────────── Bottleneck: Latent underwater representation
  ├── [UpSampling2D]  ─────────── Spatial upsampling (64 x 64)
  ├── [Conv2D + ReLU] ─────────── Reconstruct color & edge representations
  ├── [UpSampling2D]  ─────────── Spatial upsampling (128 x 128)
  ├── [Conv2D + ReLU] ─────────── Refine color constancy
  └── [Conv2D + Sigmoid] ──────── Output normalized RGB values: [0.0, 1.0]
  │
Output: (128, 128, 3)
```

### Model Specifications Summary

- **Input Dimensions:** `(128, 128, 3)`
- **Output Dimensions:** `(128, 128, 3)`
- **Color Mode:** RGB
- **Input Normalization:** Pixel values scaled to `[0.0, 1.0]` (float32)
- **Output Activation:** Sigmoid (`[0.0, 1.0]`)
- **Loss Function:** Mean Squared Error (MSE)
- **Optimizer:** Adam
- **Format:** Native Keras 3 zip format (`.keras`)
- **Model File:** `underwater_dehazing.keras`

---

## Application Workflow

```mermaid
flowchart TD
    A["User Uploads Image (JPG/PNG)"] --> B["Image Integrity Check & Convert to RGB"]
    B --> C["Record Original Dimensions (W × H)"]
    C --> D["Resize to 128 × 128 & Cast to float32"]
    D --> E["Normalize Pixels (/ 255.0) & Add Batch Dimension"]
    E --> F["Feedforward through CNN Model (underwater_dehazing.keras)"]
    F --> G["Postprocess: Denormalize (* 255), Clip [0, 255], uint8 RGB"]
    G --> H["Rescale to Original Dimensions (W × H) via Lanczos"]
    H --> I["Display Side-by-Side Comparison & Latency Metric"]
    I --> J["User Downloads Enhanced PNG / Resets Application"]
```

1. **Upload:** User provides a JPG, JPEG, or PNG file.
2. **Preprocessing:** PIL validates file integrity, converts to RGB mode, caches original canvas dimensions, resizes to `(128, 128)`, converts to float32 array, normalizes by `255.0`, and expands batch dimension to `(1, 128, 128, 3)`.
3. **Inference:** Pre-cached Keras model executes a forward pass on CPU.
4. **Postprocessing:** Squeezes batch dimension, multiplies by `255.0`, clips to `[0, 255]`, casts to `uint8`, and resizes to original dimensions via high-quality Lanczos resampling.
5. **Display & Export:** Visual results and processing time are rendered, and the user can download the enhanced image.

---

## Project Folder Structure

```text
Underwater-Dehazing/
│
├── .streamlit/
│   └── config.toml               # Streamlit ocean theme & server configuration
│
├── underwater_dehazing.keras      # Pre-trained CNN model weights
├── app.py                         # Streamlit UI, session state, and layout
├── utils.py                       # Model loading, validation, pre/postprocessing
├── requirements.txt               # Locked production dependencies
├── README.md                      # Comprehensive project documentation
└── .gitignore                     # Git exclusion rules (keeps .keras tracked)
```

---

## Installation Instructions

### Prerequisites

- **Operating System:** Windows, macOS, or Linux
- **Python:** Version 3.11 recommended
- **Git:** Installed on local machine

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/Underwater-Dehazing.git
cd Underwater-Dehazing
```

### 2. Create a Virtual Environment

On Windows:
```bash
python -m venv venv
venv\Scripts\activate
```

On macOS / Linux:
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

With your virtual environment activated, launch the Streamlit application:

```bash
python -m streamlit run app.py
```

The application will start and be accessible in your web browser at:

```
http://localhost:8501
```

To stop the application, press `Ctrl + C` in your terminal.

---

## Streamlit Community Cloud Deployment

Follow these steps to deploy AquaClear AI on Streamlit Community Cloud:

1. **Push to GitHub:**
   Ensure all files (including `underwater_dehazing.keras` and `.streamlit/config.toml`) are committed and pushed to your GitHub repository:
   ```bash
   git add .
   git commit -m "Deploy AquaClear AI underwater dehazing application"
   git branch -M main
   git remote add origin https://github.com/<your-username>/Underwater-Dehazing.git
   git push -u origin main
   ```

2. **Sign in to Streamlit Community Cloud:**
   - Navigate to [https://share.streamlit.io/](https://share.streamlit.io/).
   - Sign in with your GitHub account.

3. **Deploy New App:**
   - Click **"New app"** (or **"Create app"**).
   - Select your repository: `<your-username>/Underwater-Dehazing`.
   - Set the Branch to: `main`.
   - Set the Main file path to: `app.py`.
   - Under **Advanced settings**, ensure Python version is set to **3.11**.

4. **Launch:**
   - Click **"Deploy!"**.
   - Streamlit Cloud will install the dependencies specified in `requirements.txt` and launch the app with a public URL (e.g., `https://aquaclear-ai.streamlit.app`).

---

## Model Limitations

- **Fixed CNN Resolution:** The CNN processes features at a fixed grid resolution of $128 \times 128$. While output interpolation restores the original image aspect ratio and dimensions, high-frequency fine details obscured by extreme turbidity cannot be synthetically invented.
- **Reference-Free Evaluation:** No synthetic or fabricated PSNR/SSIM scores are displayed. In computer vision, reference-based metrics are scientifically valid only when comparing against a ground-truth reference image.
- **Extreme Scattering:** Severe backscatter (such as thick particulate snow directly in front of the lens) or complete absence of natural light may yield partial color correction rather than total restoration.

---

## Future Improvements

- **Attention Mechanisms & Residual Dense Blocks:** Integrate spatial and channel attention (e.g., CBAM, RCAB) to preserve edge fidelity.
- **High-Resolution Multi-Scale Processing:** Implement patch-based or progressive multi-scale inference ($256 \times 256$, $512 \times 512$) to improve high-frequency details.
- **Dark Channel Prior (DCP) Fusion:** Blend optical physical priors (Underwater DCP) with learned CNN features for hybrid dehazing.
- **Video Dehazing Pipeline:** Extend inference to underwater ROV video streams with temporal frame consistency.

---

## License

This project is open-source and distributed under the [MIT License](LICENSE).

---

**AquaClear AI** | *Powered by Deep Learning & Computer Vision*

