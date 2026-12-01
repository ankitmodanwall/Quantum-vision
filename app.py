import time
from pathlib import Path
from textwrap import dedent

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps
from torchvision import transforms

try:
    from streamlit_drawable_canvas import st_canvas
    CANVAS_AVAILABLE = True
except Exception:
    st_canvas = None
    CANVAS_AVAILABLE = False

from classical_cnn import CNN
from hqnn_parallel import HQNNParallel
from hqnn_quanv import HQNNQuanv


# =========================================================
# 1. APP CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATASET_DIR = BASE_DIR / "dataset"
DEVICE = torch.device("cpu")

PAGES = [
    "Home",
    "Digit Prediction",
    "Model Comparison",
    "Visual Analytics",
    "About Models",
]

st.set_page_config(
    page_title="Quantum Vision | Research Lab",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_CONFIGS = {
    "Classical CNN": {
        "class": CNN,
        "checkpoint": "classical_cnn.pth",
        "image_size": 28,
        "quantum_params": 0,
        "architecture": "Convolutional Neural Network",
        "description": "Classical convolutional baseline for MNIST digit recognition.",
        "csv": "cnn_baseline.csv",
    },
    "HQNN-Parallel": {
        "class": HQNNParallel,
        "checkpoint": "hqnn_parallel_1000.pth",
        "image_size": 28,
        "quantum_params": 180,
        "architecture": "CNN + Parallel Quantum Circuits",
        "description": "Classical feature extraction followed by parallel quantum processing.",
        "csv": "hqnn_parallel_results.csv",
    },
    "HQNN-Quanv": {
        "class": HQNNQuanv,
        "checkpoint": "hqnn_quanv_14x14.pth",
        "image_size": 14,
        "quantum_params": 16,
        "architecture": "Quantum Convolutional Neural Network",
        "description": "Quantum circuits process local image patches to create feature maps.",
        "csv": "hqnn_quanv_results.csv",
    },
}


# =========================================================
# 2. THEME / HTML HELPERS
# =========================================================

def html(content: str):
    """Render HTML as one continuous Markdown HTML block.

    Streamlit's Markdown parser can treat HTML after blank lines as
    literal text. Removing blank lines keeps the complete fragment
    inside the same HTML block.
    """
    cleaned = dedent(content).strip()
    cleaned = "\n".join(
        line for line in cleaned.splitlines()
        if line.strip()
    )
    st.markdown(cleaned, unsafe_allow_html=True)


st.markdown(
    """
    <style>
    :root {
        --bg: #080d19;
        --panel: rgba(17, 29, 51, 0.76);
        --panel-border: rgba(125, 165, 255, 0.19);
        --cyan: #67e8f9;
        --blue: #38bdf8;
        --violet: #a78bfa;
        --muted: #94a3b8;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 8% 4%, rgba(37,99,235,.19), transparent 34%),
            radial-gradient(ellipse at 92% 72%, rgba(124,58,237,.17), transparent 38%),
            var(--bg);
        color: #e2e8f0;
    }

    [data-testid="stHeader"] {
        background: rgba(8,13,25,.72);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111c32 0%, #090f1d 100%);
        border-right: 1px solid #263650;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #b8c5d8;
    }

    [data-testid="stMetric"] {
        background: rgba(19,33,57,.78);
        border: 1px solid var(--panel-border);
        border-radius: 16px;
        padding: 16px 18px;
        transition: transform .22s ease, border-color .22s ease, box-shadow .22s ease;
    }

    [data-testid="stMetric"]:hover {
        transform: translateY(-4px);
        border-color: rgba(56,189,248,.65);
        box-shadow: 0 10px 30px rgba(56,189,248,.10);
    }

    [data-testid="stMetricLabel"] {
        color: #a9b8ce !important;
    }

    [data-testid="stMetricValue"] {
        color: #f8fafc !important;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(17,29,51,.56);
        border: 1px solid var(--panel-border);
        border-radius: 16px;
    }

    .stButton > button {
        border: 1px solid rgba(103,232,249,.55);
        border-radius: 12px;
        color: white;
        background: linear-gradient(100deg, #2563eb, #6d28d9);
        font-weight: 650;
        transition: all .2s ease;
    }

    .stButton > button:hover {
        border-color: #67e8f9;
        box-shadow: 0 0 22px rgba(56,189,248,.25);
        transform: translateY(-2px);
        color: white;
    }

    [data-testid="stFileUploader"] {
        background: rgba(17,29,51,.42);
        border: 1px dashed rgba(103,232,249,.35);
        border-radius: 14px;
        padding: 12px;
    }

    [data-testid="stDataFrame"], [data-testid="stTable"] {
        border: 1px solid var(--panel-border);
        border-radius: 12px;
        overflow: hidden;
    }

    h1, h2, h3 {
        color: #f1f5f9;
        letter-spacing: -.35px;
    }

    hr {
        border-color: rgba(148,163,184,.18);
    }

    .hero-kicker {
        color: #67e8f9;
        letter-spacing: 3px;
        font-size: 11px;
        font-weight: 800;
        text-transform: uppercase;
    }

    .hero-title {
        font-size: clamp(34px, 5vw, 56px);
        line-height: 1.05;
        font-weight: 850;
        letter-spacing: -2px;
        margin: 8px 0;
        background: linear-gradient(95deg, #67e8f9 0%, #60a5fa 45%, #c4b5fd 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero-subtitle {
        color: #a9b8ce;
        font-size: 15px;
        line-height: 1.7;
        max-width: 720px;
        margin: 0 auto;
    }

    .section-eyebrow {
        color: #67e8f9;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 4px;
    }

    .small-muted {
        color: #94a3b8;
        font-size: 13px;
    }

    .result-digit {
        font-size: 54px;
        line-height: 1.1;
        font-weight: 850;
        text-align: center;
        color: #f8fafc;
        text-shadow: 0 0 22px rgba(56,189,248,.32);
    }

    .result-label {
        text-align: center;
        color: #94a3b8;
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 1.5px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 3. 3D QUANTUM ANIMATION
# =========================================================

def render_quantum_atom():
    html("""
    <div style="display:flex;justify-content:center;align-items:center;
                height:270px;perspective:900px;overflow:hidden;">
      <div style="position:relative;width:210px;height:210px;
                  transform-style:preserve-3d;
                  animation:floatAtom 5s ease-in-out infinite;">
        <div style="position:absolute;inset:65px;border-radius:50%;
                    background:radial-gradient(circle at 35% 30%,
                    #ecfeff,#38bdf8 25%,#4338ca 65%,#090f24);
                    box-shadow:0 0 35px #38bdf8,0 0 75px #6366f1;
                    animation:pulseAtom 2.5s ease-in-out infinite;"></div>

        <div style="position:absolute;inset:28px;border:2px solid #67e8f9;
                    border-radius:50%;transform:rotateX(65deg);
                    box-shadow:0 0 15px #38bdf8;
                    animation:orbitA 5s linear infinite;"></div>

        <div style="position:absolute;inset:28px;border:2px solid #a78bfa;
                    border-radius:50%;transform:rotateY(65deg);
                    box-shadow:0 0 15px #8b5cf6;
                    animation:orbitB 6s linear infinite;"></div>

        <div style="position:absolute;inset:28px;border:2px solid #60a5fa;
                    border-radius:50%;transform:rotateX(65deg) rotateY(65deg);
                    animation:orbitC 7s linear infinite;"></div>

        <div style="position:absolute;top:20px;left:100px;width:12px;
                    height:12px;border-radius:50%;background:#67e8f9;
                    box-shadow:0 0 20px #67e8f9;"></div>
      </div>
    </div>

    <style>
    @keyframes orbitA {
      from {transform:rotateX(65deg) rotateZ(0deg);}
      to {transform:rotateX(65deg) rotateZ(360deg);}
    }
    @keyframes orbitB {
      from {transform:rotateY(65deg) rotateZ(0deg);}
      to {transform:rotateY(65deg) rotateZ(-360deg);}
    }
    @keyframes orbitC {
      from {transform:rotateX(65deg) rotateY(65deg) rotateZ(0deg);}
      to {transform:rotateX(65deg) rotateY(65deg) rotateZ(360deg);}
    }
    @keyframes floatAtom {
      0%,100% {transform:translateY(0) rotateY(0deg);}
      50% {transform:translateY(-10px) rotateY(12deg);}
    }
    @keyframes pulseAtom {
      0%,100% {transform:scale(1);}
      50% {transform:scale(1.08);}
    }
    </style>
    """)


# =========================================================
# 4. MODEL LOADING
# =========================================================

@st.cache_resource
def load_models():
    loaded_models = {}
    model_status = {}

    for model_name, config in MODEL_CONFIGS.items():
        checkpoint_path = MODELS_DIR / config["checkpoint"]

        try:
            if not checkpoint_path.exists():
                raise FileNotFoundError(
                    f"Checkpoint not found: {checkpoint_path}"
                )

            model = config["class"]()

            state_dict = torch.load(
                checkpoint_path,
                map_location=DEVICE,
                weights_only=True,
            )

            model.load_state_dict(state_dict)
            model.to(DEVICE)
            model.eval()

            loaded_models[model_name] = model
            model_status[model_name] = "Loaded"

        except Exception as error:
            model_status[model_name] = f"Error: {error}"

    return loaded_models, model_status


MODELS, MODEL_STATUS = load_models()


# =========================================================
# 5. IMAGE PREPROCESSING
# =========================================================

def preprocess_image(image, model_name, invert=False):
    """
    Convert uploaded/drawn image into the input format
    expected by the selected model.
    """

    config = MODEL_CONFIGS[model_name]
    image_size = config["image_size"]

    image = image.convert("L")

    if invert:
        image = ImageOps.invert(image)

    image = ImageOps.fit(
        image,
        (image_size, image_size),
        method=Image.Resampling.LANCZOS,
    )

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])

    tensor = transform(image).unsqueeze(0)

    return tensor.to(DEVICE), image


# =========================================================
# 6. MODEL PREDICTION
# =========================================================

def predict_digit(model_name, image_tensor):
    """
    Return predicted digit, class probabilities,
    top-3 predictions and inference time.
    """

    if model_name not in MODELS:
        raise RuntimeError(
            f"{model_name} is not loaded. Check model status."
        )

    model = MODELS[model_name]

    start_time = time.perf_counter()

    with torch.inference_mode():
        output = model(image_tensor)

        if isinstance(output, (tuple, list)):
            output = output[0]

        probabilities = torch.softmax(output, dim=1)

    inference_time = time.perf_counter() - start_time

    probabilities = probabilities.squeeze(0).cpu().numpy()

    predicted_digit = int(np.argmax(probabilities))

    top_indices = np.argsort(probabilities)[::-1][:3]

    top_three = [
        {
            "digit": int(index),
            "probability": float(probabilities[index]),
        }
        for index in top_indices
    ]

    return {
        "predicted_digit": predicted_digit,
        "confidence": float(probabilities[predicted_digit]),
        "probabilities": probabilities,
        "top_three": top_three,
        "inference_time": inference_time,
    }


# =========================================================
# 7. LOAD EXPERIMENT RESULTS
# =========================================================

@st.cache_data
def load_experiment_results():
    results = {}

    for model_name, config in MODEL_CONFIGS.items():
        csv_path = DATASET_DIR / config["csv"]

        if csv_path.exists():
            try:
                results[model_name] = pd.read_csv(csv_path)
            except Exception:
                results[model_name] = pd.DataFrame()
        else:
            results[model_name] = pd.DataFrame()

    return results


EXPERIMENT_RESULTS = load_experiment_results()


# =========================================================
# 8. SIDEBAR NAVIGATION
# =========================================================

# Apply navigation requested by Home buttons BEFORE the radio is created.
if "selected_page" in st.session_state:
    requested = st.session_state.pop("selected_page")
    if requested in PAGES:
        st.session_state["nav_page"] = requested

with st.sidebar:
    st.markdown(
        """
        <div style="text-align:center;padding:12px 0 22px;">
            <div style="font-size:38px;">⚛️</div>
            <div style="font-size:21px;font-weight:850;
                        color:#e2e8f0;">QUANTUM VISION</div>
            <div style="font-size:10px;letter-spacing:3px;
                        color:#67e8f9;">RESEARCH LAB</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "NAVIGATION",
        PAGES,
        key="nav_page",
        label_visibility="visible",
    )

    st.markdown("---")

    st.markdown("### Model Status")

    for model_name, status in MODEL_STATUS.items():
        if status == "Loaded":
            st.markdown(f"🟢 **{model_name}**")
        else:
            st.markdown(f"🔴 **{model_name}**")

    st.markdown("---")

    st.markdown(
        """
        <div style="font-size:12px;color:#94a3b8;line-height:1.8;">
            <b style="color:#67e8f9;">PROJECT</b><br>
            Quantum Image Classification<br><br>
            <b style="color:#67e8f9;">DATASET</b><br>
            MNIST Handwritten Digits<br><br>
            <b style="color:#67e8f9;">FRAMEWORKS</b><br>
            PyTorch · PennyLane · Streamlit
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# 9. COMMON HEADER
# =========================================================

def render_page_header(kicker, heading, description):
    html(f"""
    <div style="margin-bottom:25px;">
        <div class="section-eyebrow">{kicker}</div>
        <h1 style="margin:4px 0 8px;">{heading}</h1>
        <div style="color:#94a3b8;font-size:14px;">
            {description}
        </div>
    </div>
    """)


# =========================================================
# 10. HOME DASHBOARD
# =========================================================

def home_page():

    html("""
    <div style="text-align:center;padding:20px 0 0;">
        <div class="hero-kicker">
            QUANTUM MACHINE LEARNING RESEARCH
        </div>
        <div class="hero-title">
            Quantum Vision
        </div>
        <div class="hero-subtitle">
            Explore handwritten digit recognition using
            classical deep learning and hybrid quantum
            neural network architectures.
        </div>
    </div>
    """)

    render_quantum_atom()

    st.markdown("")

    loaded_count = sum(
        1 for status in MODEL_STATUS.values()
        if status == "Loaded"
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Models", len(MODEL_CONFIGS))

    with col2:
        st.metric("Loaded Models", loaded_count)

    with col3:
        st.metric("Dataset", "MNIST")

    with col4:
        st.metric("Classes", "10")

    st.markdown("---")

    render_page_header(
        "ARCHITECTURES",
        "Explore the models",
        "Three model architectures are available in this research project.",
    )

    model_columns = st.columns(3)

    model_colors = {
        "Classical CNN": "#38bdf8",
        "HQNN-Parallel": "#a78bfa",
        "HQNN-Quanv": "#67e8f9",
    }

    for index, (model_name, config) in enumerate(MODEL_CONFIGS.items()):

        with model_columns[index]:

            status = MODEL_STATUS.get(model_name, "Not loaded")
            status_label = "Loaded" if status == "Loaded" else "Error"

            status_color = "#4ade80" if status == "Loaded" else "#f87171"
            color = model_colors[model_name]
            icon = "🧠" if index == 0 else "⚛️"

            html(f"""
            <div style="
                background:linear-gradient(
                    145deg,
                    rgba(23,39,67,.95),
                    rgba(11,19,36,.95)
                );
                border:1px solid rgba(125,165,255,.20);
                border-radius:18px;
                padding:20px;
                min-height:220px;
            ">
                <div style="font-size:28px;margin-bottom:12px;">
                    {icon}
                </div>
                <div style="
                    font-size:19px;
                    font-weight:800;
                    color:{color};
                    margin-bottom:9px;
                ">
                    {model_name}
                </div>
                <div style="
                    font-size:12px;
                    color:#94a3b8;
                    line-height:1.7;
                    min-height:65px;
                ">
                    {config["description"]}
                </div>
                <div style="
                    margin-top:15px;
                    font-size:11px;
                    color:{status_color};
                    font-weight:750;
                ">
                    ● {status_label}
                </div>
            </div>
            """)

    st.markdown("---")

    render_page_header(
        "QUICK ACCESS",
        "Start experimenting",
        "Choose an experiment to explore the capabilities of the models.",
    )

    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.markdown("### 🔍 Digit Prediction")
            st.write(
                "Upload an image or draw a handwritten digit "
                "and test the trained models."
            )

            if st.button(
                "Open Digit Prediction",
                use_container_width=True,
            ):
                st.session_state["selected_page"] = "Digit Prediction"
                st.rerun()

    with col2:
        with st.container(border=True):
            st.markdown("### 📊 Model Comparison")
            st.write(
                "Compare model architectures and available "
                "experimental results."
            )

            if st.button(
                "Open Model Comparison",
                use_container_width=True,
            ):
                st.session_state["selected_page"] = "Model Comparison"
                st.rerun()


# =========================================================
# 11. FOOTER
# =========================================================

def render_footer():
    st.markdown("---")

    html("""
    <div style="
        text-align:center;
        color:#64748b;
        font-size:11px;
        padding:12px 0 20px;
    ">
        ⚛️ QUANTUM VISION · QUANTUM IMAGE CLASSIFICATION
        <br>
        Built with PyTorch · PennyLane · Streamlit
    </div>
    """)


# =========================================================
# 12. DIGIT PREDICTION PAGE
# =========================================================

def get_canvas_image(canvas):
    """Return the drawn digit as a grayscale PIL image, or None.

    Newer streamlit-drawable-canvas versions raise RuntimeError when
    image_data is read before the canvas has produced an image, so
    every access is guarded.
    """
    if canvas is None:
        return None

    try:
        data = canvas.image_data
    except Exception:
        return None

    if data is None:
        return None

    rgb = np.asarray(data)[..., :3]

    # Blank canvas (all black) means nothing has been drawn yet.
    if rgb.sum() == 0:
        return None

    return Image.fromarray(rgb.astype("uint8")).convert("L")


def digit_prediction_page():

    render_page_header(
        "AI INFERENCE LAB",
        "Digit Prediction",
        "Upload an image or draw a handwritten digit to test your trained models.",
    )

    if not MODELS:
        st.error(
            "No models could be loaded. Check the model status "
            "in the sidebar and verify your checkpoint files."
        )
        return

    selected_model = st.selectbox(
        "Select model",
        list(MODELS.keys()),
    )

    config = MODEL_CONFIGS[selected_model]

    st.caption(
        f"Architecture: {config['architecture']} | "
        f"Input size: {config['image_size']} × {config['image_size']}"
    )

    upload_tab, draw_tab = st.tabs([
        "📁 Upload Image",
        "✍️ Draw Digit",
    ])

    input_image = None
    invert_image = False

    # -----------------------------------------------------
    # IMAGE UPLOAD
    # -----------------------------------------------------

    with upload_tab:

        uploaded_file = st.file_uploader(
            "Upload a handwritten digit image",
            type=["png", "jpg", "jpeg"],
            key="digit_upload",
        )

        if uploaded_file is not None:

            input_image = Image.open(uploaded_file).convert("L")

            # MNIST digits are white on black. If the image is mostly
            # bright, it is probably dark-on-light and needs inverting.
            auto_invert = bool(np.array(input_image).mean() > 127)

            col1, col2 = st.columns(2)

            with col1:
                st.image(
                    input_image,
                    caption="Uploaded image",
                    use_container_width=True,
                )

            with col2:
                st.markdown("### Image settings")

                invert_image = st.checkbox(
                    "Invert image colours",
                    value=auto_invert,
                    key=f"upload_invert_{uploaded_file.name}_{uploaded_file.size}",
                )

                st.caption(
                    "Auto-detected from brightness. Enable inversion "
                    "if your digit is dark on a light background."
                )

    # -----------------------------------------------------
    # DRAWING CANVAS
    # -----------------------------------------------------

    with draw_tab:

        if CANVAS_AVAILABLE:

            st.caption(
                "Draw a single digit in white on the black canvas. "
                "A drawing takes priority over an uploaded image."
            )

            canvas = st_canvas(
                fill_color="rgba(0, 0, 0, 0)",
                stroke_width=18,
                stroke_color="#FFFFFF",
                background_color="#000000",
                height=280,
                width=280,
                drawing_mode="freedraw",
                key="digit_canvas",
            )

            drawn_image = get_canvas_image(canvas)

            if drawn_image is not None:
                input_image = drawn_image
                invert_image = False

        else:

            st.info(
                "Drawing canvas is unavailable. Install it with "
                "`pip install streamlit-drawable-canvas`, or use the "
                "Upload Image tab."
            )

    st.markdown("---")

    # -----------------------------------------------------
    # ACTUAL LABEL AND PREDICTION
    # -----------------------------------------------------

    actual_digit = st.selectbox(
        "Actual digit (optional, for accuracy comparison)",
        ["Not specified"] + list(range(10)),
    )

    if st.button(
        "⚡ Predict Digit",
        use_container_width=True,
        type="primary",
    ):

        if input_image is None:

            st.warning("Please upload an image or draw a digit first.")

        else:

            try:

                image_tensor, processed_image = preprocess_image(
                    input_image,
                    selected_model,
                    invert=invert_image,
                )

                result = predict_digit(selected_model, image_tensor)

                st.session_state["last_prediction"] = {
                    "model": selected_model,
                    "result": result,
                    "actual_digit": actual_digit,
                    "image": processed_image,
                }

            except Exception as error:

                st.error(f"Prediction failed: {error}")

    # -----------------------------------------------------
    # DISPLAY PREDICTION RESULT
    # -----------------------------------------------------

    if "last_prediction" in st.session_state:

        saved = st.session_state["last_prediction"]

        if saved["model"] != selected_model:
            return

        result = saved["result"]

        st.markdown("---")

        render_page_header(
            "INFERENCE RESULT",
            "Prediction complete",
            f"Results from {selected_model}",
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Predicted Digit", result["predicted_digit"])

        with col2:
            st.metric("Confidence", f"{result['confidence'] * 100:.2f}%")

        with col3:
            st.metric("Inference Time", f"{result['inference_time']:.3f} sec")

        st.markdown("### Top 3 Predictions")

        for rank, prediction in enumerate(result["top_three"], start=1):

            digit = prediction["digit"]
            probability = prediction["probability"] * 100

            col1, col2 = st.columns([1, 5])

            with col1:
                st.markdown(f"### #{rank} · {digit}")

            with col2:
                st.progress(
                    float(prediction["probability"]),
                    text=f"{probability:.2f}%",
                )

        st.markdown("### Class Probability Distribution")

        probability_df = pd.DataFrame({
            "Digit": list(range(10)),
            "Probability": result["probabilities"] * 100,
        })

        st.bar_chart(probability_df.set_index("Digit"))

        if saved["actual_digit"] != "Not specified":

            actual = int(saved["actual_digit"])
            predicted = result["predicted_digit"]

            st.markdown("### Actual vs Predicted")

            comparison_col1, comparison_col2 = st.columns(2)

            with comparison_col1:
                st.metric("Actual Digit", actual)

            with comparison_col2:
                st.metric("Predicted Digit", predicted)

            if actual == predicted:
                st.success(
                    "Correct prediction! The predicted digit "
                    "matches the actual digit."
                )
            else:
                st.error(
                    "Incorrect prediction. The predicted digit "
                    "does not match the actual digit."
                )

        else:

            st.info(
                "Select an actual digit before prediction "
                "to see the actual-versus-predicted comparison."
            )

        with st.expander("View processed model input"):

            st.image(
                saved["image"],
                caption="Preprocessed input image",
                width=200,
            )


# =========================================================
# 13. MODEL COMPARISON PAGE
# =========================================================

def model_comparison_page():

    render_page_header(
        "MODEL BENCHMARKING",
        "Model Comparison",
        "Compare the three trained architectures and inspect their experiment results.",
    )

    comparison_data = []

    for model_name, config in MODEL_CONFIGS.items():

        comparison_data.append({
            "Model": model_name,
            "Architecture": config["architecture"],
            "Input Size": f"{config['image_size']} × {config['image_size']}",
            "Status": MODEL_STATUS.get(model_name, "Unknown"),
        })

    comparison_df = pd.DataFrame(comparison_data)

    st.markdown("### Architecture Overview")

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")

    st.markdown("### Experiment Results")

    available_results = {
        name: df
        for name, df in EXPERIMENT_RESULTS.items()
        if not df.empty
    }

    if not available_results:

        st.info(
            "No experiment CSV files found. "
            "Place your result CSV files inside the dataset folder."
        )

    else:

        selected_result_model = st.selectbox(
            "Select experiment",
            list(available_results.keys()),
        )

        result_df = available_results[selected_result_model]

        st.markdown(f"#### {selected_result_model}")

        st.dataframe(result_df, use_container_width=True)

        numeric_columns = result_df.select_dtypes(
            include=np.number
        ).columns.tolist()

        if numeric_columns:

            st.markdown("### Numeric Results")

            selected_column = st.selectbox(
                "Choose a metric",
                numeric_columns,
            )

            st.line_chart(result_df[selected_column])

    st.markdown("---")

    st.markdown("### Model Details")

    for model_name, config in MODEL_CONFIGS.items():

        with st.expander(model_name):

            st.write(config["description"])
            st.write(f"**Architecture:** {config['architecture']}")
            st.write(
                f"**Input size:** {config['image_size']} × "
                f"{config['image_size']}"
            )
            st.write(f"**Checkpoint:** {config['checkpoint']}")
            st.write(f"**Status:** {MODEL_STATUS.get(model_name)}")


# =========================================================
# 14. VISUAL ANALYTICS PAGE
# =========================================================

def visual_analytics_page():

    render_page_header(
        "RESEARCH INSIGHTS",
        "Visual Analytics",
        "Explore the available training and evaluation data.",
    )

    available_results = {
        name: df
        for name, df in EXPERIMENT_RESULTS.items()
        if not df.empty
    }

    if not available_results:

        st.warning(
            "No CSV experiment data is available yet. "
            "Check the dataset folder."
        )

        return

    selected_models = st.multiselect(
        "Select models to analyse",
        list(available_results.keys()),
        default=list(available_results.keys()),
    )

    if not selected_models:
        st.info("Select at least one model.")
        return

    for model_name in selected_models:

        df = available_results[model_name]

        st.markdown("---")

        st.markdown(f"### 📈 {model_name}")

        st.caption(f"Records available: {len(df)}")

        numeric_columns = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        if not numeric_columns:

            st.info("No numeric columns available for plotting.")

            st.dataframe(df, use_container_width=True)

            continue

        selected_metric = st.selectbox(
            f"Select metric for {model_name}",
            numeric_columns,
            key=f"metric_{model_name}",
        )

        st.line_chart(df[selected_metric])

        with st.expander("View raw experiment data"):

            st.dataframe(df, use_container_width=True)


# =========================================================
# 15. ABOUT MODELS PAGE
# =========================================================

def about_models_page():

    render_page_header(
        "PROJECT DOCUMENTATION",
        "About the Models",
        "Understand the classical and hybrid quantum architectures used in this project.",
    )

    with st.container(border=True):

        st.markdown("### 🧠 Classical CNN")

        st.write(
            """
            A Convolutional Neural Network is a classical deep
            learning architecture used for image classification.

            It uses convolutional layers to extract spatial
            features from handwritten digit images, followed
            by classification layers to predict the digit.
            """
        )

        st.markdown(
            "**Role in this project:** Classical baseline for comparison."
        )

    with st.container(border=True):

        st.markdown("### ⚛️ HQNN-Parallel")

        st.write(
            """
            A Hybrid Quantum Neural Network combines classical
            neural network operations with parameterized quantum
            circuits.

            In a parallel architecture, quantum processing
            components can process features through multiple
            quantum pathways.
            """
        )

        st.markdown(
            "**Role in this project:** Hybrid quantum-classical model."
        )

    with st.container(border=True):

        st.markdown("### ⚛️ HQNN-Quanv")

        st.write(
            """
            Quantum convolutional processing applies quantum
            circuits to local patches of an input image.

            The resulting quantum measurements are used as
            feature maps for subsequent classical neural
            network layers.
            """
        )

        st.markdown(
            "**Role in this project:** Quantum feature extraction."
        )

    st.markdown("---")

    st.markdown("### Technology Stack")

    tech1, tech2, tech3, tech4 = st.columns(4)

    with tech1:
        st.metric("Deep Learning", "PyTorch")

    with tech2:
        st.metric("Quantum ML", "PennyLane")

    with tech3:
        st.metric("Dataset", "MNIST")

    with tech4:
        st.metric("Interface", "Streamlit")

    st.markdown("---")

    st.markdown("### Project Structure")

    st.code(
        """
Quantum-Image-Classification/
│
├── app.py
├── classical_cnn.py
├── hqnn_parallel.py
├── hqnn_quanv.py
│
├── models/
│   ├── classical_cnn.pth
│   ├── hqnn_parallel_1000.pth
│   └── hqnn_quanv_14x14.pth
│
├── dataset/
│   ├── cnn_baseline.csv
│   ├── hqnn_parallel_results.csv
│   └── hqnn_quanv_results.csv
│
└── results/
        """,
        language="text",
    )


# =========================================================
# 16. MAIN APP ROUTING
# =========================================================

if page == "Home":
    home_page()

elif page == "Digit Prediction":
    digit_prediction_page()

elif page == "Model Comparison":
    model_comparison_page()

elif page == "Visual Analytics":
    visual_analytics_page()

elif page == "About Models":
    about_models_page()

render_footer()