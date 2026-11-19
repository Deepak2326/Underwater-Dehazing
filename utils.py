"""
utils.py - AquaClear AI Utility Functions

Handles model loading, image preprocessing, inference execution, and postprocessing.
Built for the AquaClear AI Underwater Image Dehazing application.
"""

import io
import os
import time
from typing import Tuple, Optional
import numpy as np
from PIL import Image, UnidentifiedImageError
import streamlit as st

# Default path to the pre-trained Keras model
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "underwater_dehazing.keras")
TARGET_SIZE = (128, 128)  # Model expects (128, 128, 3) input


@st.cache_resource(show_spinner=False)
def load_dehazing_model(model_path: str = DEFAULT_MODEL_PATH):
    """
    Loads the trained Keras CNN model from disk.
    Cached with @st.cache_resource so it is only loaded once during the session lifecycle.

    Args:
        model_path: Absolute or relative filesystem path to the .keras model file.

    Returns:
        Loaded Keras model instance.

    Raises:
        FileNotFoundError: If the model file is missing at the given path.
        RuntimeError: If model loading fails due to corruption or environment incompatibility.
    """
    if not os.path.exists(model_path):
        # Fallback to local working directory if relative path differs
        local_candidate = os.path.join(os.getcwd(), "underwater_dehazing.keras")
        if os.path.exists(local_candidate):
            model_path = local_candidate
        else:
            raise FileNotFoundError(
                f"Model file 'underwater_dehazing.keras' was not found at '{model_path}'. "
                "Please verify that the trained model file exists in the project root."
            )

    try:
        # Import keras inside function to allow lazy loading if needed
        import keras

        # Load model with compile=False for inference-only usage
        model = keras.models.load_model(model_path, compile=False)
        return model
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load the trained dehazing model: {str(exc)}"
        ) from exc


def validate_and_open_image(uploaded_file) -> Tuple[Image.Image, Tuple[int, int]]:
    """
    Validates the uploaded image file, converts it into RGB format,
    and captures its original (width, height) dimensions.

    Args:
        uploaded_file: Streamlit UploadedFile object or file-like buffer.

    Returns:
        Tuple of (PIL.Image in RGB mode, original dimensions as (width, height)).

    Raises:
        ValueError: If file is empty or invalid.
        UnidentifiedImageError: If the file cannot be recognized as a valid image.
    """
    if uploaded_file is None:
        raise ValueError("No file provided for validation.")

    try:
        # Open image using Pillow
        image = Image.open(uploaded_file)
        image.verify()  # Verify integrity

        # Reopen because verify() closes the file stream in Pillow
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        image = Image.open(uploaded_file)

        # Store original dimensions (width, height)
        original_size = image.size

        # Convert to standard RGB (handles RGBA, Grayscale, CMYK, etc.)
        if image.mode != "RGB":
            image = image.convert("RGB")

        return image, original_size

    except (UnidentifiedImageError, OSError) as err:
        raise ValueError(
            "The uploaded file is either corrupted, truncated, or not a recognized image format. "
            "Please upload a valid JPG, JPEG, or PNG image."
        ) from err


def preprocess_image(image: Image.Image, target_size: Tuple[int, int] = TARGET_SIZE) -> np.ndarray:
    """
    Prepares a PIL RGB image for inference:
    1. Resizes image to target resolution (128x128).
    2. Converts to NumPy array with float32 datatype.
    3. Normalizes pixel values to [0.0, 1.0] by dividing by 255.0.
    4. Expands dimensions to form batch shape: (1, 128, 128, 3).

    Args:
        image: PIL RGB image.
        target_size: Desired model input dimensions (width, height).

    Returns:
        np.ndarray of shape (1, 128, 128, 3) with float32 values in [0, 1].
    """
    # Resize using high-quality anti-aliasing filter
    resized_img = image.resize(target_size, resample=Image.Resampling.LANCZOS)

    # Convert to float32 NumPy array
    img_array = np.array(resized_img, dtype=np.float32)

    # Normalize pixel values
    img_array = img_array / 255.0

    # Add batch dimension: (128, 128, 3) -> (1, 128, 128, 3)
    input_batch = np.expand_dims(img_array, axis=0)

    return input_batch


def postprocess_output(predicted_array: np.ndarray, original_size: Tuple[int, int]) -> Image.Image:
    """
    Postprocesses the model prediction:
    1. Removes the batch dimension (shape becomes (128, 128, 3)).
    2. Scales pixel values from [0.0, 1.0] to [0.0, 255.0].
    3. Clips values to [0, 255] and casts to uint8.
    4. Converts array to a PIL RGB image.
    5. Resizes back to the original image dimensions.

    Args:
        predicted_array: Raw output array from CNN with shape (1, 128, 128, 3) or (128, 128, 3).
        original_size: Target dimensions (width, height) to match original input.

    Returns:
        Enhanced PIL.Image resized to original dimensions.
    """
    # Remove batch dimension if present
    if predicted_array.ndim == 4:
        output = np.squeeze(predicted_array, axis=0)
    else:
        output = predicted_array

    # Multiply by 255, clip to [0, 255], and convert to uint8
    output = output * 255.0
    output = np.clip(output, 0.0, 255.0).astype(np.uint8)

    # Create PIL image
    enhanced_pil = Image.fromarray(output, mode="RGB")

    # Resize back to original uploaded dimensions
    enhanced_pil = enhanced_pil.resize(original_size, resample=Image.Resampling.LANCZOS)

    return enhanced_pil


def dehaze_image(model, image: Image.Image, original_size: Tuple[int, int]) -> Tuple[Image.Image, float]:
    """
    Full inference pipeline:
    Preprocesses input -> executes CNN forward pass -> postprocesses output.
    Measures and returns elapsed inference time.

    Args:
        model: Loaded Keras model.
        image: PIL RGB image.
        original_size: Original image (width, height) tuple.

    Returns:
        Tuple of (Enhanced PIL.Image, inference_time_in_seconds).
    """
    start_time = time.perf_counter()

    # Preprocess
    input_tensor = preprocess_image(image, TARGET_SIZE)

    # Inference (CPU-compatible, verbose=0 for clean logs)
    prediction = model.predict(input_tensor, verbose=0)

    # Postprocess back to original dimensions
    enhanced_image = postprocess_output(prediction, original_size)

    elapsed_time = time.perf_counter() - start_time
    return enhanced_image, elapsed_time


def convert_image_to_bytes(image: Image.Image, img_format: str = "PNG") -> bytes:
    """
    Converts a PIL image into a binary byte buffer for downloading.

    Args:
        image: PIL image to export.
        img_format: Desired image format (default: "PNG").

    Returns:
        Bytes containing the encoded image.
    """
    buffer = io.BytesIO()
    image.save(buffer, format=img_format, optimize=True)
    return buffer.getvalue()

