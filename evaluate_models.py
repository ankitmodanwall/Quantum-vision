
import time
from sympy import true
import torch
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from torchvision import datasets, transforms

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from classical_cnn import CNN
from hqnn_parallel import HQNNParallel
from hqnn_quanv import HQNNQuanv


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DEVICE = torch.device("cpu")

SAMPLES = 100

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

MODEL_CONFIGS = {
    "Classical CNN": {
        "class": CNN,
        "checkpoint": "classical_cnn.pth",
        "size": 28,
        "normalize": True
    },

    "HQNN-Parallel": {
        "class": HQNNParallel,
        "checkpoint": "hqnn_parallel_1000.pth",
        "size": 28,
        "normalize": True
    },

    "HQNN-Quanv": {
        "class": HQNNQuanv,
        "checkpoint": "hqnn_quanv_14x14.pth",
        "size": 14,
        "normalize": True
    }
}


# ==========================================
# 2. LOAD MNIST TEST DATASET
# ==========================================

print("\nLoading MNIST test dataset...")

test_dataset = datasets.MNIST(
    root=str(BASE_DIR / "data"),
    train=False,
    download=True,
    transform=transforms.ToTensor()
)

if SAMPLES > len(test_dataset):
    raise ValueError("Requested samples exceed test dataset size.")

indices = list(range(SAMPLES))

print(f"Selected {SAMPLES} common test images.")


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

def load_model(name, config):

    model = config["class"]().to(DEVICE)

    checkpoint_path = (
        BASE_DIR / "models" / config["checkpoint"]
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint, strict=True)

    model.eval()

    print(f"{name} checkpoint loaded successfully.")

    return model


# ==========================================
# 4. IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image, config):

    image = transforms.Resize(
        (config["size"], config["size"])
    )(image)

    image = image.unsqueeze(0)

    if config["normalize"]:

        image = transforms.Normalize(
            (0.5,),
            (0.5,)
        )(image)

    return image.to(DEVICE)


# ==========================================
# 5. CONFUSION MATRIX
# ==========================================

def save_confusion_matrix(name, matrix):

    plt.figure(figsize=(8, 6))

    plt.imshow(matrix, interpolation="nearest")

    plt.title(f"{name} Confusion Matrix")

    plt.colorbar()

    plt.xticks(range(10))
    plt.yticks(range(10))

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    for i in range(10):
        for j in range(10):

            plt.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center"
            )

    plt.tight_layout()

    safe_name = (
        name.lower()
        .replace("-", "_")
        .replace(" ", "_")
    )

    output_path = (
        RESULTS_DIR / f"{safe_name}_confusion_matrix.png"
    )

    plt.savefig(output_path, dpi=150)

    plt.close()

    print(f"Confusion matrix saved: {output_path.name}")


# ==========================================
# 6. EVALUATE MODEL
# ==========================================

def evaluate_model(name, config):

    print("\n" + "=" * 45)
    print(f"EVALUATING: {name}")
    print("=" * 45)

    model = load_model(name, config)

    true_labels = []
    predicted_labels = []

    total_inference_time = 0.0

    for index in indices:

        image, label = test_dataset[index]

        image = preprocess_image(image, config)

        start_time = time.perf_counter()

        with torch.inference_mode():

            output = model(image)

            prediction = output.argmax(dim=1).item()

        inference_time = (
            time.perf_counter() - start_time
        )

        total_inference_time += inference_time

        true_labels.append(label)
        predicted_labels.append(prediction)

        # Print first 20 Quanv predictions
        if name == "HQNN-Quanv" and index < 20:

            print(
                f"Image {index + 1}: "
                f"Actual = {label}, "
                f"Predicted = {prediction}"
            )

        if (index + 1) % 20 == 0:

            print(
                f"Processed {index + 1}/{SAMPLES}"
            )

    # ======================================
    # METRICS
    # ======================================

    accuracy = accuracy_score(
        true_labels,
        predicted_labels
    ) * 100

    precision = precision_score(
        true_labels,
        predicted_labels,
        average="macro",
        zero_division=0
    ) * 100

    recall = recall_score(
        true_labels,
        predicted_labels,
        average="macro",
        zero_division=0
    ) * 100

    f1 = f1_score(
        true_labels,
        predicted_labels,
        average="macro",
        zero_division=0
    ) * 100

    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=list(range(10))
    )

    average_time = (
        total_inference_time / SAMPLES
    )

    # ======================================
    # DISPLAY RESULTS
    # ======================================

    print("\nMODEL RESULTS")

    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Precision: {precision:.2f}%")
    print(f"Recall: {recall:.2f}%")
    print(f"F1 Score: {f1:.2f}%")

    print(
        f"Total Inference Time: "
        f"{total_inference_time:.3f} seconds"
    )

    print(
        f"Average Inference Time: "
        f"{average_time:.4f} seconds"
    )

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            true_labels,
            predicted_labels,
            labels=list(range(10)),
            zero_division=0
        )
    )

    save_confusion_matrix(name, matrix)

    return {

        "Model": name,

        "Test_Samples": SAMPLES,

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1_Score": f1,

        "Total_Inference_Time": total_inference_time,

        "Average_Inference_Time": average_time
    }


# ==========================================
# 7. MAIN FUNCTION
# ==========================================

def main():

    results = []

    for name, config in MODEL_CONFIGS.items():

        result = evaluate_model(
            name,
            config
        )

        results.append(result)

    # Create comparison dataframe

    df = pd.DataFrame(results)

    # Save evaluation CSV

    output_file = (
        RESULTS_DIR / "model_evaluation_100.csv"
    )

    df.to_csv(
        output_file,
        index=False
    )

    # ======================================
    # FINAL COMPARISON
    # ======================================

    print("\n")
    print("=" * 65)
    print("FINAL MODEL PERFORMANCE COMPARISON")
    print("=" * 65)

    print(
        df.to_string(index=False)
    )

    print("\nCSV saved successfully:")
    print(output_file)

    print("\nALL MODELS EVALUATED SUCCESSFULLY!")


# ==========================================
# 8. EXECUTION
# ==========================================

if __name__ == "__main__":

    main()
