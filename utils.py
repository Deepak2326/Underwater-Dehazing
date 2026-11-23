"""
utils.py - AquaClear AI Utility Functions

Handles model loading, image validation, preprocessing, inference execution,
and postprocessing for both AquaClear v2 (Residual U-Net) and v1 (Autoencoder).
"""

import io
import os
import time
from typing import Tuple, Dict, Any, Optional
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Catalog of available models
AVAILABLE_MODELS: Dict[str, Dict[str, Any]] = {
    "v2": {
        "id": "v2",
        "name": "AquaClear v2 (Residual U-Net)",
        "filename": "underwater_dehazing_v2.keras",
        "target_size": (256, 256),
        "architecture": "Residual U-Net with Skip Connections",
        "loss_type": "Composite (L1 + SSIM + Sobel Edges + Color Constancy)",
        "resolution_label": "256 × 256 px",
        "description": "State-of-the-art Residual U-Net preserving high-frequency edge details and correcting color casts.",
        "is_default": True,
    },
    "v1": {
        "id": "v1",
        "name": "AquaClear v1 (Autoencoder)",
        "filename": "underwater_dehazing.keras",
        "target_size": (128, 128),
        "architecture": "Encoder-Decoder CNN Autoencoder",
        "loss_type": "Mean Squared Error (MSE)",
        "resolution_label": "128 × 128 px",
        "description": "Baseline convolutional autoencoder trained on UIEB benchmark.",
        "is_default": False,
    },
}

# Primary model default
DEFAULT_MODEL_KEY = "v2"


def get_model_path(model_key: str = DEFAULT_MODEL_KEY) -> str:
    """Resolves filesystem path for the specified model key."""
    model_meta = AVAILABLE_MODELS.get(model_key, AVAILABLE_MODELS[DEFAULT_MODEL_KEY])
    filename = model_meta["filename"]

    # 1. Check relative to current file
    path = os.path.join(BASE_DIR, filename)
    if os.path.exists(path):
        return path

    # 2. Check current working directory
    path_cwd = os.path.join(os.getcwd(), filename)
    if os.path.exists(path_cwd):
        return path_cwd

    # 3. Fallback to v1 if v2 is requested but not found
    if model_key != "v1":
        fallback_v1 = os.path.join(BASE_DIR, AVAILABLE_MODELS["v1"]["filename"])
        if os.path.exists(fallback_v1):
            return fallback_v1

    raise FileNotFoundError(
        f"Trained model '{filename}' was not found in the project root '{BASE_DIR}'."
    )


@st.cache_resource(show_spinner=False)
def load_dehazing_model(model_key: str = DEFAULT_MODEL_KEY):
    """
    Loads a trained Keras model from disk.
    Cached via @st.cache_resource so weights are retained in memory.

    Args:
        model_key: 'v2' (default) or 'v1'.

    Returns:
        Loaded Keras model instance.
    """
    model_path = get_model_path(model_key)
    try:
        import keras

        model = keras.models.load_model(model_path, compile=False)
        return model
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load the model '{os.path.basename(model_path)}': {str(exc)}"
        ) from exc


def validate_and_open_image(uploaded_file) -> Tuple[Image.Image, Tuple[int, int]]:
    """
    Validates the uploaded image file, corrects EXIF orientation,
    converts to standard RGB, and captures original (width, height) dimensions.

    Args:
        uploaded_file: Streamlit UploadedFile or file-like buffer.

    Returns:
        Tuple of (PIL.Image in RGB mode, original dimensions as (width, height)).
    """
    if uploaded_file is None:
        raise ValueError("No file provided for validation.")

    try:
        # Open and verify integrity
        image = Image.open(uploaded_file)
        image.verify()

        # Reopen after verify
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        image = Image.open(uploaded_file)

        # Correct orientation based on EXIF tag (critical for phone/camera photos)
        image = ImageOps.exif_transpose(image)

        # Store original dimensions
        original_size = image.size

        # Convert to RGB mode
        if image.mode != "RGB":
            image = image.convert("RGB")

        return image, original_size

    except (UnidentifiedImageError, OSError) as err:
        raise ValueError(
            "The uploaded file is either corrupted, truncated, or not a recognized image format. "
            "Please upload a valid JPG, JPEG, or PNG image."
        ) from err


def preprocess_image(image: Image.Image, target_size: Tuple[int, int]) -> np.ndarray:
    """
    Preprocesses PIL image for model inference:
    1. Resizes image to the model's target resolution (256x256 for v2, 128x128 for v1).
    2. Converts to float32 NumPy array.
    3. Normalizes pixel values into [0.0, 1.0].
    4. Expands batch dimension to (1, H, W, 3).
    """
    # High-quality bilinear / lanczos resampling
    resized_img = image.resize(target_size, resample=Image.Resampling.BILINEAR)

    # Convert to float32 array
    img_array = np.asarray(resized_img, dtype=np.float32)

    # Normalize to [0.0, 1.0]
    img_array = img_array / 255.0

    # Expand batch dimension
    input_batch = np.expand_dims(img_array, axis=0)
    return input_batch


def postprocess_output(predicted_array: np.ndarray, original_size: Tuple[int, int]) -> Image.Image:
    """
    Postprocesses model prediction:
    1. Strips batch dimension if present.
    2. Clips values to [0.0, 1.0] (essential for v2 residual connections: input + delta).
    3. Denormalizes to [0, 255], rounds, and casts to uint8.
    4. Reconstructs RGB PIL Image.
    5. Rescales back to the user's original image canvas size via Lanczos.
    """
    if predicted_array.ndim == 4:
        output = np.squeeze(predicted_array, axis=0)
    else:
        output = predicted_array

    # Clip safely to [0.0, 1.0]
    output = np.clip(output, 0.0, 1.0)

    # Denormalize to uint8 RGB
    output_uint8 = np.uint8(np.rint(output * 255.0))

    # Convert to PIL
    enhanced_pil = Image.fromarray(output_uint8, mode="RGB")

    # Resize back to original uploaded dimensions
    enhanced_pil = enhanced_pil.resize(original_size, resample=Image.Resampling.LANCZOS)
    return enhanced_pil


def dehaze_image(
    model,
    image: Image.Image,
    original_size: Tuple[int, int],
    target_size: Tuple[int, int] = (256, 256),
) -> Tuple[Image.Image, float]:
    """
    Runs the full dehazing pipeline and measures inference time.

    Args:
        model: Loaded Keras model instance.
        image: PIL RGB input image.
        original_size: Tuple of (width, height) of original input.
        target_size: Target inference resolution tuple (e.g. (256, 256) or (128, 128)).

    Returns:
        Tuple of (enhanced_image_pil, elapsed_time_seconds).
    """
    start_time = time.perf_counter()

    input_tensor = preprocess_image(image, target_size)
    prediction = model.predict(input_tensor, verbose=0)
    enhanced_image = postprocess_output(prediction, original_size)

    elapsed_time = time.perf_counter() - start_time
    return enhanced_image, elapsed_time


def convert_image_to_bytes(image: Image.Image, img_format: str = "PNG") -> bytes:
    """Encodes a PIL image into bytes for download buttons."""
    buffer = io.BytesIO()
    image.save(buffer, format=img_format, optimize=True)
    return buffer.getvalue()
