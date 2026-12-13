# AquaClear AI · Underwater Image Dehazing

AquaClear AI is a Streamlit app that uses convolutional neural networks to reduce haze and correct color casts in underwater photographs. Upload a photo, compare the enhanced image with the original, and download the result as a PNG.

Two trained Keras models are included. You can run both locally on a CPU without downloading the training dataset.

[Explore the models](#models) · [Run locally](#run-locally) · [Train in Google Colab](#train-in-google-colab)

## Models

| Model | Architecture | App input size | Model file |
| --- | --- | --- | --- |
| **AquaClear v2** (default) | Residual U-Net | 256 × 256 RGB | [underwater_dehazing_v2.keras](underwater_dehazing_v2.keras) |
| **AquaClear v1** | Convolutional autoencoder | 128 × 128 RGB | [underwater_dehazing.keras](underwater_dehazing.keras) |

**v2** learns a correction that it adds to the input image. Skip connections pass features from the encoder to the decoder, helping retain boundaries and textures. Its training loss combines pixel error, structural similarity, edge differences, and color differences.

**v1** compresses the image into a smaller representation and reconstructs it through upsampling and convolution. It serves as a baseline for comparing the two approaches.

## Run locally

Use Git and Python 3.11. Clone the repository and create a virtual environment.

```bash
git clone https://github.com/Deepak2326/Underwater-Dehazing.git
cd Underwater-Dehazing
python -m venv .venv
```

Activate the environment with the command for your shell.

| Shell | Command |
| --- | --- |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Windows Command Prompt | `.venv\Scripts\activate.bat` |
| macOS or Linux | `source .venv/bin/activate` |

Install the dependencies and launch the app from the repository root.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501) or the local URL printed in your terminal.

## Enhance a photo

1. In the sidebar, leave **Active Model** set to **AquaClear v2**.
2. Upload a JPG, JPEG, or PNG file up to 50 MB.
3. Select **Enhance Image**. Review the original and enhanced photos side by side, along with the processing time.
4. Select **Download Enhanced Image** to save the PNG. For example, uploading `reef.jpg` with v2 produces `aquaclear_v2_reef.png`.
5. Switch to **AquaClear v1** and run **Enhance Image** again to compare the same photo. Look at edges, shadow detail, and color shifts in both results.

### How image size affects the result

The app checks the image, applies EXIF orientation, converts it to RGB, and scales pixel values to the range [0, 1]. It resizes the photo to the selected model's square input size before inference. After prediction, it clips the output values and uses Lanczos resampling to return the image to its original dimensions.

A 4000 × 3000 photo therefore downloads at 4000 × 3000, even though v2 processed it at 256 × 256. Fine textures may soften, and colors are estimates. Keep the original photo for reference.

## Train in Google Colab

[Open the v2 notebook in Colab](https://colab.research.google.com/github/Deepak2326/Underwater-Dehazing/blob/main/training/UIEB_improved.ipynb) or download [UIEB_improved.ipynb](training/UIEB_improved.ipynb).

The notebook uses paired images from the Underwater Image Enhancement Benchmark (UIEB). Supply the dataset separately in Google Drive.

| Google Drive location | Contents |
| --- | --- |
| `MyDrive/UIEB/raw/` | Original underwater photographs |
| `MyDrive/UIEB/reference/` | Corresponding enhanced reference images |
| `MyDrive/underwater_dehazing.keras` | Optional v1 model for comparison |
| `MyDrive/UIEB/aquaclear_v2/` | Output folder created by the notebook |

1. Arrange at least 100 matching pairs. Each pair must share a filename stem and image dimensions. For example, `raw/reef_01.jpg` pairs with `reference/reef_01.png`.
2. Select a GPU runtime in Colab, run the first cell, and authorize Google Drive access.
3. Run the remaining cells in order. The notebook checks the pairs, removes duplicate inputs, and prepares training, validation, and test splits.
4. Train for up to 80 epochs with a batch size of 8. The notebook uses early stopping and restores the checkpoint with the highest validation PSNR.
5. Review the evaluation files before replacing the bundled v2 model. The export cell saves `underwater_dehazing_v2.keras` and verifies that reloading it reproduces the model's output on a test input.

### Evaluate the model

The notebook compares the raw input and v2 output against reference images on the test split. It includes v1 when the optional model is present. **PSNR** measures pixel-level reconstruction quality, while **SSIM** measures structural similarity. Higher values indicate closer agreement with the reference for both metrics.

| Output | What to inspect |
| --- | --- |
| `evaluation.json` | Test metrics for the input and available models |
| `test_comparison.png` | Visual examples from the test split |
| `training.csv` | Training and validation metrics by epoch |
| `splits.json` | Image assignments for each split |

The repository includes the evaluation code but no saved benchmark results.

## Project files

- [app.py](app.py) builds the Streamlit interface, manages model selection, and handles downloads.
- [utils.py](utils.py) loads Keras models and handles image validation, preprocessing, inference, and resizing with Pillow and NumPy.
- [requirements.txt](requirements.txt) lists the dependencies for local inference.
- [training/](training/) contains the Colab notebook and supporting Python scripts.
- [.streamlit/config.toml](.streamlit/config.toml) sets the theme, upload limit, and server options.
