"""
AquaClear AI – Underwater Image Dehazing Using CNN
Main Streamlit Application
"""

import streamlit as st
from PIL import Image
import utils

# ==========================================
# Page Configuration
# ==========================================
st.set_page_config(
    page_title="AquaClear AI – Underwater Image Dehazing",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==========================================
# Custom Ocean Theme Styling (HTML / CSS)
# ==========================================
st.markdown(
    """
    <style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Overall App Background Gradient */
    .stApp {
        background: radial-gradient(circle at 15% 15%, #0d264f 0%, #07162c 45%, #030a16 100%);
        color: #e2e8f0;
    }

    /* Hide standard Streamlit header and footer */
    header[data-testid="stHeader"] {
        background-color: transparent !important;
    }
    footer {visibility: hidden;}

    /* Glassmorphism Card Container */
    .glass-card {
        background: rgba(13, 32, 64, 0.65);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(0, 242, 254, 0.18);
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 24px;
        box-shadow: 0 10px 30px -10px rgba(0, 8, 20, 0.6);
        transition: border-color 0.3s ease, box-shadow 0.3s ease;
    }
    .glass-card:hover {
        border-color: rgba(0, 242, 254, 0.35);
        box-shadow: 0 14px 35px -8px rgba(0, 242, 254, 0.12);
    }

    /* Badges */
    .badge-tag {
        display: inline-block;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 4px 12px;
        border-radius: 9999px;
        background: rgba(0, 242, 254, 0.12);
        color: #00f2fe;
        border: 1px solid rgba(0, 242, 254, 0.3);
        margin-bottom: 12px;
    }

    .badge-subtle {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 500;
        padding: 3px 10px;
        border-radius: 6px;
        background: rgba(255, 255, 255, 0.06);
        color: #94a3b8;
        border: 1px solid rgba(255, 255, 255, 0.08);
    }

    /* Hero Header */
    .hero-title {
        font-size: 2.5rem;
        font-weight: 800;
        line-height: 1.15;
        background: linear-gradient(135deg, #ffffff 30%, #70e1f5 70%, #00f2fe 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 8px;
    }

    .hero-tagline {
        font-size: 1.15rem;
        font-weight: 400;
        color: #38bdf8;
        margin-bottom: 16px;
    }

    .hero-desc {
        font-size: 0.95rem;
        line-height: 1.6;
        color: #cbd5e1;
        max-width: 820px;
    }

    /* Metric pill boxes */
    .metric-box {
        display: flex;
        flex-direction: column;
        background: rgba(7, 22, 44, 0.8);
        border: 1px solid rgba(0, 242, 254, 0.2);
        border-radius: 12px;
        padding: 14px 18px;
        text-align: center;
    }
    .metric-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.25rem;
        font-weight: 700;
        color: #00f2fe;
    }
    .metric-label {
        font-size: 0.78rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 4px;
    }

    /* Step Card */
    .step-card {
        background: rgba(10, 25, 48, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 18px;
        height: 100%;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .step-card:hover {
        transform: translateY(-2px);
        border-color: rgba(0, 242, 254, 0.35);
    }
    .step-number {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 32px;
        height: 32px;
        border-radius: 50%;
        background: linear-gradient(135deg, #00c6ff, #0072ff);
        color: #ffffff;
        font-weight: 700;
        font-size: 0.9rem;
        margin-bottom: 12px;
    }
    .step-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #f1f5f9;
        margin-bottom: 6px;
    }
    .step-text {
        font-size: 0.85rem;
        line-height: 1.5;
        color: #94a3b8;
    }

    /* Note Banner */
    .note-banner {
        background: rgba(30, 58, 95, 0.4);
        border-left: 3px solid #00f2fe;
        border-radius: 0 10px 10px 0;
        padding: 12px 16px;
        font-size: 0.85rem;
        line-height: 1.5;
        color: #cbd5e1;
        margin-top: 14px;
    }

    /* Custom Streamlit Button Styling */
    div.stButton > button {
        background: linear-gradient(135deg, #00c6ff 0%, #0072ff 100%) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 10px 24px !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        letter-spacing: 0.02em !important;
        box-shadow: 0 4px 15px rgba(0, 198, 255, 0.3) !important;
        transition: all 0.25s ease !important;
    }
    div.stButton > button:hover {
        background: linear-gradient(135deg, #00f2fe 0%, #4facfe 100%) !important;
        box-shadow: 0 6px 20px rgba(0, 242, 254, 0.5) !important;
        transform: translateY(-1px) !important;
    }
    div.stButton > button:active {
        transform: translateY(1px) !important;
    }

    /* Custom Streamlit Download Button */
    div.stDownloadButton > button {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 10px 24px !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        box-shadow: 0 4px 15px rgba(16, 185, 129, 0.3) !important;
        transition: all 0.25s ease !important;
    }
    div.stDownloadButton > button:hover {
        background: linear-gradient(135deg, #34d399 0%, #059669 100%) !important;
        box-shadow: 0 6px 20px rgba(52, 211, 153, 0.5) !important;
        transform: translateY(-1px) !important;
    }

    /* Secondary Reset Button Styling */
    div[data-testid="stButton"] button[kind="secondary"] {
        background: rgba(255, 255, 255, 0.08) !important;
        color: #cbd5e1 !important;
        border: 1px solid rgba(255, 255, 255, 0.15) !important;
        box-shadow: none !important;
    }
    div[data-testid="stButton"] button[kind="secondary"]:hover {
        background: rgba(239, 68, 68, 0.18) !important;
        border-color: rgba(239, 68, 68, 0.4) !important;
        color: #fca5a5 !important;
    }

    /* File Uploader styling */
    div[data-testid="stFileUploader"] {
        border-radius: 12px;
        background: rgba(10, 25, 48, 0.45);
        border: 1px dashed rgba(0, 242, 254, 0.3);
        padding: 16px;
    }

    /* Footer styling */
    .app-footer {
        text-align: center;
        padding: 32px 0 16px 0;
        margin-top: 40px;
        border-top: 1px solid rgba(255, 255, 255, 0.08);
        color: #64748b;
        font-size: 0.85rem;
    }
    .app-footer span {
        color: #38bdf8;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# Initialize Session State
# ==========================================
if "original_image" not in st.session_state:
    st.session_state["original_image"] = None
if "original_size" not in st.session_state:
    st.session_state["original_size"] = None
if "enhanced_image" not in st.session_state:
    st.session_state["enhanced_image"] = None
if "inference_time" not in st.session_state:
    st.session_state["inference_time"] = None
if "uploaded_filename" not in st.session_state:
    st.session_state["uploaded_filename"] = None
if "uploader_key" not in st.session_state:
    st.session_state["uploader_key"] = 0


def reset_app():
    """Resets the application session state to process another image."""
    st.session_state["original_image"] = None
    st.session_state["original_size"] = None
    st.session_state["enhanced_image"] = None
    st.session_state["inference_time"] = None
    st.session_state["uploaded_filename"] = None
    st.session_state["uploader_key"] += 1
    st.rerun()


# ==========================================
# Load Model Resource
# ==========================================
model = None
model_load_error = None
try:
    model = utils.load_dehazing_model()
except Exception as err:
    model_load_error = str(err)


# ==========================================
# Header & Hero Section
# ==========================================
st.markdown(
    """
    <div class="glass-card">
        <div class="badge-tag">AquaClear AI • Deep Learning Suite</div>
        <div class="hero-title">AquaClear AI</div>
        <div class="hero-tagline">Bringing Clarity to the Underwater World.</div>
        <div class="hero-desc">
            Transform hazy, low-visibility underwater imagery into clear, color-balanced visuals. 
            Powered by a specialized <strong>Convolutional Neural Network (CNN)</strong> trained on benchmark 
            underwater datasets to mitigate optical scattering, color distortion, and water turbidity.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Show model loading error if present
if model_load_error:
    st.error(
        f"**Model Initialization Error:** {model_load_error}\n\n"
        "Ensure `underwater_dehazing.keras` is located in the application root directory."
    )

# ==========================================
# Image Upload Section
# ==========================================
st.markdown(
    """
    <div style="margin-bottom: 12px;">
        <h3 style="color: #f1f5f9; font-size: 1.35rem; margin-bottom: 4px; font-weight: 700;">
            Image Upload
        </h3>
        <p style="color: #94a3b8; font-size: 0.9rem; margin-bottom: 16px;">
            Select or drag and drop a hazy underwater photograph to restore.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

upload_col1, upload_col2 = st.columns([1.2, 1], gap="large")

with upload_col1:
    uploaded_file = st.file_uploader(
        "Choose an underwater image",
        type=["jpg", "jpeg", "png"],
        key=f"uploader_{st.session_state['uploader_key']}",
        help="Supported formats: JPG, JPEG, PNG. RGB conversion will be applied automatically.",
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        try:
            # Check if this is a newly uploaded file
            if st.session_state.get("uploaded_filename") != uploaded_file.name:
                valid_img, img_dims = utils.validate_and_open_image(uploaded_file)
                st.session_state["original_image"] = valid_img
                st.session_state["original_size"] = img_dims
                st.session_state["uploaded_filename"] = uploaded_file.name
                # Invalidate previous enhancement if a new image was uploaded
                st.session_state["enhanced_image"] = None
                st.session_state["inference_time"] = None

        except ValueError as val_err:
            st.error(f"**Image Error:** {str(val_err)}")
            st.session_state["original_image"] = None
            st.session_state["original_size"] = None
        except Exception as e:
            st.error(f"**Unexpected Error:** Failed to read image: {str(e)}")
            st.session_state["original_image"] = None
            st.session_state["original_size"] = None

with upload_col2:
    if st.session_state["original_image"] is not None:
        w, h = st.session_state["original_size"]
        st.markdown(
            f"""
            <div style="background: rgba(13, 32, 64, 0.5); border: 1px solid rgba(0, 242, 254, 0.15); border-radius: 12px; padding: 14px 18px; margin-bottom: 14px;">
                <div style="font-size: 0.85rem; color: #94a3b8;">Original File Details</div>
                <div style="font-size: 0.95rem; font-weight: 600; color: #f8fafc; margin-top: 2px;">
                    {st.session_state['uploaded_filename']}
                </div>
                <div style="font-size: 0.85rem; color: #38bdf8; margin-top: 4px;">
                    Dimensions: <strong>{w} × {h} px</strong> • Mode: <strong>RGB</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        enhance_btn_disabled = (model is None)
        if st.button("Enhance Image", disabled=enhance_btn_disabled, use_container_width=True):
            if model is None:
                st.error("Cannot run inference because the model is not loaded.")
            else:
                with st.spinner("Dehazing image with AquaClear CNN..."):
                    try:
                        enhanced_img, elapsed = utils.dehaze_image(
                            model=model,
                            image=st.session_state["original_image"],
                            original_size=st.session_state["original_size"],
                        )
                        st.session_state["enhanced_image"] = enhanced_img
                        st.session_state["inference_time"] = elapsed
                    except Exception as inf_err:
                        st.error(f"**Inference Failed:** {str(inf_err)}")
    else:
        st.info("Upload an image in JPG, JPEG, or PNG format to begin enhancement.")

# ==========================================
# Results Section
# ==========================================
if st.session_state["original_image"] is not None and st.session_state["enhanced_image"] is not None:
    st.markdown("<hr style='border: none; border-top: 1px solid rgba(0, 242, 254, 0.15); margin: 36px 0 24px 0;' />", unsafe_allow_html=True)

    st.markdown(
        """
        <div style="display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 18px;">
            <div>
                <h3 style="color: #f1f5f9; font-size: 1.45rem; font-weight: 700; margin-bottom: 4px;">
                    Dehazing Results
                </h3>
                <p style="color: #94a3b8; font-size: 0.88rem; margin: 0;">
                    Side-by-side comparison between the uploaded input and the CNN enhanced visual.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Metrics display row
    orig_w, orig_h = st.session_state["original_size"]
    inf_sec = st.session_state["inference_time"]
    inf_ms = inf_sec * 1000.0

    met_col1, met_col2, met_col3 = st.columns(3)
    with met_col1:
        st.markdown(
            f"""
            <div class="metric-box">
                <span class="metric-value">{orig_w} × {orig_h}</span>
                <span class="metric-label">Original Dimensions</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with met_col2:
        st.markdown(
            """
            <div class="metric-box">
                <span class="metric-value">128 × 128</span>
                <span class="metric-label">CNN Feature Grid</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with met_col3:
        st.markdown(
            f"""
            <div class="metric-box">
                <span class="metric-value">{inf_sec:.3f} s <span style="font-size: 0.85rem; color: #94a3b8;">({inf_ms:.1f} ms)</span></span>
                <span class="metric-label">Processing Time</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='margin-bottom: 20px;'></div>", unsafe_allow_html=True)

    # Side-by-Side Images
    img_col1, img_col2 = st.columns(2, gap="medium")

    with img_col1:
        st.markdown(
            """
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <span style="font-weight: 600; color: #94a3b8; font-size: 0.95rem;">Original Hazy Image</span>
                <span class="badge-subtle">Raw Input</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.image(
            st.session_state["original_image"],
            use_container_width=True,
        )

    with img_col2:
        st.markdown(
            """
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <span style="font-weight: 600; color: #00f2fe; font-size: 0.95rem;">AI-Enhanced Image</span>
                <span class="badge-tag" style="margin-bottom: 0; padding: 2px 8px; font-size: 0.68rem;">AquaClear CNN</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.image(
            st.session_state["enhanced_image"],
            use_container_width=True,
        )

    # Note on resolution
    st.markdown(
        """
        <div class="note-banner">
            <strong>Architecture Note:</strong> The neural network generates predictions at 
            a standard <strong>128 × 128 resolution</strong> before high-quality bicubic interpolation resizes 
            the result back to original image dimensions. While overall contrast, color constancy, and turbidity 
            attenuation are restored, resizing does not artificially reconstruct fine details lost to severe underwater scattering.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Action buttons: Download & Reset
    st.markdown("<div style='margin-top: 24px;'></div>", unsafe_allow_html=True)
    action_col1, action_col2, _ = st.columns([1, 1, 1.5])

    with action_col1:
        # Download enhanced image
        enhanced_bytes = utils.convert_image_to_bytes(st.session_state["enhanced_image"], img_format="PNG")
        download_name = f"aquaclear_enhanced_{st.session_state['uploaded_filename'].rsplit('.', 1)[0]}.png"
        st.download_button(
            label="Download Enhanced Image",
            data=enhanced_bytes,
            file_name=download_name,
            mime="image/png",
            use_container_width=True,
        )

    with action_col2:
        st.button(
            label="Reset & Enhance Another",
            on_click=reset_app,
            type="secondary",
            use_container_width=True,
        )

elif st.session_state["original_image"] is not None and st.session_state["enhanced_image"] is None:
    # Image uploaded but not enhanced yet: preview original
    st.markdown("<hr style='border: none; border-top: 1px solid rgba(0, 242, 254, 0.15); margin: 24px 0;' />", unsafe_allow_html=True)
    st.markdown(
        """
        <div style="margin-bottom: 12px;">
            <h4 style="color: #f1f5f9; font-size: 1.15rem; font-weight: 600;">Uploaded Image Preview</h4>
            <p style="color: #94a3b8; font-size: 0.85rem;">Click the <strong>"Enhance Image"</strong> button above to run the CNN model.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    preview_col1, _ = st.columns([1.2, 1])
    with preview_col1:
        st.image(
            st.session_state["original_image"],
            caption=f"Input: {st.session_state['uploaded_filename']} ({st.session_state['original_size'][0]} × {st.session_state['original_size'][1]} px)",
            use_container_width=True,
        )

# ==========================================
# How It Works Section
# ==========================================
st.markdown("<hr style='border: none; border-top: 1px solid rgba(255, 255, 255, 0.08); margin: 48px 0 28px 0;' />", unsafe_allow_html=True)

st.markdown(
    """
    <div style="margin-bottom: 20px;">
        <div class="badge-tag">End-to-End Pipeline</div>
        <h3 style="color: #f1f5f9; font-size: 1.45rem; font-weight: 700; margin-bottom: 6px;">
            How It Works
        </h3>
        <p style="color: #94a3b8; font-size: 0.9rem; margin: 0;">
            The four-stage processing workflow transforms raw underwater captures into balanced, high-contrast imagery.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

stage_col1, stage_col2, stage_col3, stage_col4 = st.columns(4, gap="medium")

with stage_col1:
    st.markdown(
        """
        <div class="step-card">
            <div class="step-number">1</div>
            <div class="step-title">Upload Image</div>
            <div class="step-text">
                Accepts JPG, JPEG, or PNG formats. The file is validated for integrity, converted to RGB color mode, and original dimensions are cached.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with stage_col2:
    st.markdown(
        """
        <div class="step-card">
            <div class="step-number">2</div>
            <div class="step-title">Image Preprocessing</div>
            <div class="step-text">
                Resized to 128 × 128 px, converted to float32 NumPy array, normalized into [0.0, 1.0], and expanded with a batch dimension to shape (1, 128, 128, 3).
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with stage_col3:
    st.markdown(
        """
        <div class="step-card">
            <div class="step-number">3</div>
            <div class="step-title">CNN Prediction</div>
            <div class="step-text">
                Passed through the Convolutional Autoencoder network. Encoder layers extract latent features while decoder layers reconstruct clear color spectra.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with stage_col4:
    st.markdown(
        """
        <div class="step-card">
            <div class="step-number">4</div>
            <div class="step-title">Enhanced Image</div>
            <div class="step-text">
                Model output is denormalized to [0, 255], clipped, cast to uint8 RGB, and interpolated back to the original image canvas dimensions.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ==========================================
# About the Model Section
# ==========================================
st.markdown("<div style='margin-top: 36px;'></div>", unsafe_allow_html=True)

with st.expander("Technical Overview & Model Architecture", expanded=False):
    arch_col1, arch_col2 = st.columns([1.1, 1], gap="large")

    with arch_col1:
        st.markdown(
            """
            #### Convolutional Autoencoder Architecture
            The underlying dehazing model employs an **Encoder-Decoder Convolutional Neural Network** designed for image-to-image translation:
            - **Input Layer:** Accepts normalized RGB tensors of shape `(128, 128, 3)`.
            - **Encoder:** Multiple `Conv2D` layers paired with `MaxPooling2D` downsampling to capture spatial hierarchies and turbidity patterns.
            - **Bottleneck:** Compact latent representation encapsulating structural underwater scene geometry.
            - **Decoder:** Symmetric `UpSampling2D` and `Conv2D` transpose blocks that progressively restore resolution and adjust color channels.
            - **Output Layer:** Final `Conv2D` layer with **Sigmoid** activation producing normalized pixel values bounded in `[0.0, 1.0]`.
            """
        )

    with arch_col2:
        st.markdown(
            """
            #### Training Benchmark & Execution
            - **Dataset:** Trained on the **UIEB (Underwater Image Enhancement Benchmark)** dataset, comprising real-world underwater images paired with high-quality reference targets.
            - **Learning Paradigm:** Supervised deep learning optimizing **Mean Squared Error (MSE)** loss with the **Adam** optimizer.
            - **Framework:** Developed with **TensorFlow / Keras** in modern `.keras` format.
            - **Inference Profile:** Lightweight CPU-compatible inference, requiring no specialized GPU or external cloud APIs.
            """
        )

# ==========================================
# Footer
# ==========================================
st.markdown(
    """
    <div class="app-footer">
        <span>AquaClear AI</span> | Powered by Deep Learning & Computer Vision
    </div>
    """,
    unsafe_allow_html=True,
)

