
import streamlit as st
import torch
import pandas as pd
import time
from pathlib import Path
from PIL import Image, ImageOps
from torchvision import transforms

from classical_cnn import CNN
from hqnn_parallel import HQNNParallel
from hqnn_quanv import HQNNQuanv


# -----------------------------
# CONFIGURATION
# -----------------------------

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATASET_DIR = BASE_DIR / "dataset"

DEVICE = torch.device("cpu")

st.set_page_config(
    page_title="Quantum Image Classification",
    page_icon="🔬",
    layout="wide"
)


# -----------------------------
# MODEL LOADING
# -----------------------------

@st.cache_resource
def load_models():

    models = {}

    model_configs = {
        "Classical CNN": (CNN, "classical_cnn.pth"),
        "HQNN-Parallel": (
            HQNNParallel,
            "hqnn_parallel_1000.pth"
        ),
        "HQNN-Quanv": (
            HQNNQuanv,
            "hqnn_quanv_14x14.pth"
        )
    }

    for name, (model_class, checkpoint_name) in model_configs.items():

        model = model_class().to(DEVICE)

        checkpoint_path = MODELS_DIR / checkpoint_name

        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=True
        )

        model.load_state_dict(checkpoint, strict=True)
        model.eval()

        models[name] = model

    return models


# -----------------------------
# IMAGE PREPROCESSING
# -----------------------------

def preprocess_image(image, size):

    image = ImageOps.grayscale(image)
    image = ImageOps.invert(image)

    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor()
    ])

    tensor = transform(image).unsqueeze(0)

    return tensor.to(DEVICE)


# -----------------------------
# PREDICTION
# -----------------------------

def predict(model, image_tensor):

    start = time.perf_counter()

    with torch.inference_mode():
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)
        confidence, predicted = torch.max(probabilities, dim=1)

    elapsed = time.perf_counter() - start

    return {
        "digit": predicted.item(),
        "confidence": confidence.item() * 100,
        "time": elapsed
    }


# -----------------------------
# SIDEBAR
# -----------------------------

st.sidebar.title("🔬 Project Menu")

page = st.sidebar.radio(
    "Navigate",
    [
        "Home",
        "Digit Prediction",
        "Model Comparison",
        "About Models"
    ]
)


# -----------------------------
# HOME
# -----------------------------

if page == "Home":

    st.title("🔬 Quantum Image Classification")

    st.write(
        "An interactive handwritten digit classification "
        "system comparing Classical CNN and Hybrid Quantum "
        "Neural Network architectures."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("Classification Models", "3")
    col2.metric("Dataset", "MNIST")
    col3.metric("Classes", "0–9")

    st.subheader("Available Models")

    st.markdown("""
    - **Classical CNN:** Traditional convolutional neural network.
    - **HQNN-Parallel:** Hybrid quantum neural network with
      parallel quantum circuits.
    - **HQNN-Quanv:** Quantum convolution-based image classifier.
    """)

    st.info(
        "Upload a handwritten digit to compare predictions "
        "from all three trained models."
    )


# -----------------------------
# DIGIT PREDICTION
# -----------------------------

elif page == "Digit Prediction":

    st.title("✍️ Handwritten Digit Prediction")

    uploaded_file = st.file_uploader(
        "Upload a handwritten digit image",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns([1, 2])

        with col1:
            st.image(
                image,
                caption="Uploaded Image",
                width=250
            )

        with col2:

            if st.button("Predict with All Models", type="primary"):

                with st.spinner("Loading trained models..."):

                    try:
                        models = load_models()

                        results = {}

                        for name, model in models.items():

                            image_size = (
                                14 if name == "HQNN-Quanv" else 28
                            )

                            tensor = preprocess_image(
                                image,
                                image_size
                            )

                            results[name] = predict(
                                model,
                                tensor
                            )

                        st.success("Prediction completed!")

                        st.subheader("Prediction Results")

                        columns = st.columns(3)

                        for column, (name, result) in zip(
                            columns, results.items()
                        ):

                            with column:

                                st.metric(
                                    name,
                                    f"Digit {result['digit']}"
                                )

                                st.metric(
                                    "Confidence",
                                    f"{result['confidence']:.2f}%"
                                )

                                st.metric(
                                    "Inference Time",
                                    f"{result['time']:.3f} sec"
                                )

                        st.subheader("Model Prediction Comparison")

                        chart_data = pd.DataFrame({
                            "Model": list(results.keys()),
                            "Predicted Digit": [
                                r["digit"] for r in results.values()
                            ]
                        })

                        st.dataframe(
                            chart_data,
                            use_container_width=True,
                            hide_index=True
                        )

                    except Exception as error:

                        st.error(
                            f"Prediction failed: {error}"
                        )


# -----------------------------
# MODEL COMPARISON
# -----------------------------

elif page == "Model Comparison":

    st.title("📊 Model Performance Comparison")

    files = {
        "Classical CNN": "cnn_baseline.csv",
        "HQNN-Parallel": "hqnn_parallel_results.csv",
        "HQNN-Quanv": "hqnn_quanv_results.csv"
    }

    frames = []

    for name, filename in files.items():

        path = DATASET_DIR / filename

        if path.exists():

            frame = pd.read_csv(path)
            frames.append(frame)

    if frames:

        data = pd.concat(frames, ignore_index=True)

        st.subheader("Recorded Evaluation Metrics")

        columns = [
            "Model",
            "Test_Accuracy",
            "Precision",
            "Recall",
            "F1_Score",
            "Total_Parameters",
            "Quantum_Parameters"
        ]

        available = [
            column for column in columns
            if column in data.columns
        ]

        st.dataframe(
            data[available],
            use_container_width=True,
            hide_index=True
        )

        if "Test_Accuracy" in data.columns:

            st.subheader("Test Accuracy")

            accuracy_data = data.set_index("Model")[
                "Test_Accuracy"
            ]

            st.bar_chart(accuracy_data)

        if "F1_Score" in data.columns:

            st.subheader("F1 Score")

            f1_data = data.set_index("Model")["F1_Score"]

            st.bar_chart(f1_data)

        st.warning(
            "These are previously recorded results. "
            "The models were evaluated with different "
            "sample counts and image resolutions, so this "
            "is not yet a controlled comparison."
        )

    else:

        st.warning("No evaluation CSV files found.")


# -----------------------------
# ABOUT MODELS
# -----------------------------

elif page == "About Models":

    st.title("🧠 About the Models")

    st.subheader("1. Classical CNN")

    st.write(
        "A conventional convolutional neural network "
        "for handwritten digit classification."
    )

    st.subheader("2. HQNN-Parallel")

    st.write(
        "A hybrid architecture combining classical "
        "convolutional layers and parallel quantum circuits."
    )

    st.subheader("3. HQNN-Quanv")

    st.write(
        "A quantum convolution approach that processes "
        "small image patches through quantum circuits."
    )

    st.info(
        "All three models use their existing trained checkpoints."
    )


# -----------------------------
# FOOTER
# -----------------------------

st.divider()

st.caption(
    "Quantum Image Classification | PyTorch + PennyLane + Streamlit"
)
