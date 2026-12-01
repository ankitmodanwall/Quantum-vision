# Quantum Vision
### Hybrid Quantum-Classical Neural Networks for Image Classification

**Quantum Vision** is a research-oriented image classification project implementing and comparing classical and hybrid quantum-classical deep learning architectures using the MNIST handwritten digit dataset.

The project explores how quantum circuits can be integrated into classical neural networks for image classification through three model architectures:

- Classical Convolutional Neural Network (CNN)
- Hybrid Quantum Neural Network – Parallel (HQNN-Parallel)
- Hybrid Quantum Neural Network – Quanvolutional (HQNN-Quanv)

The project also includes a Streamlit-based interface for model evaluation and image prediction.

---

## Project Objectives

- Implement a classical CNN baseline for image classification.
- Develop hybrid quantum-classical neural network architectures.
- Explore quantum circuit integration into deep learning workflows.
- Compare model performance using standard classification metrics.
- Build an interactive application for model inference and evaluation.

## Model Architectures

### 1. Classical CNN

A conventional convolutional neural network used as the baseline model.

**Purpose:**
- Extract spatial features from input images.
- Learn hierarchical image representations.
- Classify handwritten digits into 10 classes.

### 2. HQNN-Parallel

A Hybrid Quantum Neural Network architecture integrating quantum processing into a classical neural network.

**Implementation details:**
- Classical convolutional feature extraction.
- Quantum processing using parametrized quantum circuits.
- Four quantum circuit channels.
- Trainable quantum parameters: 180.
- Classical classification layer for digit prediction.

### 3. HQNN-Quanv

A hybrid quantum architecture based on quantum convolution (quanvolution).

**Implementation details:**
- Image feature extraction through quantum circuits.
- Four-qubit quantum circuit.
- Four output measurements/features.
- Quantum feature maps generated from image patches.
- Trainable quantum parameters: 16.

The implemented quanvolutional feature output has the shape `[1, 4, 196, 4]` for a single input sample.

---

## Experimental Results

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

### Performance Comparison

| Model | Test Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Classical CNN | 99.13% | 99.13% | 99.13% | 99.13% |
| HQNN-Parallel | 93.00% | 92.82% | 92.92% | 92.72% |
| HQNN-Quanv | Pending final evaluation | — | — | — |

**Experimental notes:**
- The Classical CNN baseline achieved 99.13% test accuracy.
- HQNN-Parallel achieved 93.00% test accuracy in the 1,000-image training experiment.
- HQNN-Quanv is included as the third architecture; its final evaluation metrics will be added after the completed experiment.

Results are from the project's recorded experiments and may vary with training configuration and execution environment.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch, Torchvision |
| Quantum Computing | PennyLane |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| Machine Learning Metrics | Scikit-learn |
| Interactive Interface | Streamlit |
| Development | Jupyter Notebook, VS Code |

## Project Structure

```text
Quantum-Image-Classification/
│
├── app.py
├── app_backup.py
│
├── classical_cnn.py
├── hqnn_parallel.py
├── hqnn_quanv.py
│
├── evaluate_models.py
│
├── hqnn-quanv-implementation.ipynb
│
├── test_cnn.py
├── test_parallel.py
├── test_quanv.py
├── debug_quanv.py
│
├── models/
│   ├── classical_cnn.pth
│   ├── hqnn_parallel_1000.pth
│   └── hqnn_quanv_14x14.pth
│
├── results/
│   ├── classical_cnn_confusion_matrix.png
│   ├── hqnn_parallel_confusion_matrix.png
│   ├── hqnn_quanv_confusion_matrix.png
│   ├── model_evaluation_100.csv
│   ├── custom_prediction_results.csv
│   └── single_prediction_results.csv
│
├── data/                  # Downloaded MNIST data (not tracked)
├── dataset/               # Local datasets (not tracked)
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/ankitmodanwall/Quantum-vision.git
cd Quantum-vision
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

Open the local Streamlit URL displayed in your terminal, usually:

```text
http://localhost:8501
```

## Evaluation

The project evaluates the models through classification metrics and confusion matrices.

The generated experimental outputs are stored in the `results/` directory.

## Research Background

This project is based on the implementation and exploration of hybrid quantum machine learning approaches for image classification, with reference to:

**Quantum machine learning for image classification** — Senokosov et al., Machine Learning: Science and Technology, 2024.

## Future Improvements

- Complete comparative evaluation of all three architectures.
- Optimize quantum circuit configurations.
- Investigate training efficiency and computational overhead.
- Explore performance on larger image datasets.
- Improve the interactive Streamlit dashboard.
- Investigate scalability of hybrid quantum-classical models.

## Author

**Ankit Modanwal**

B.Tech – Information Technology

Interests: Artificial Intelligence, Machine Learning, Quantum Machine Learning and Deep Learning.

- GitHub: [@ankitmodanwall](https://github.com/ankitmodanwall)
- LinkedIn: [Ankit Modanwal](https://linkedin.com/in/ankit-modanwal)

---

*Quantum Vision — Exploring the intersection of Quantum Computing and Artificial Intelligence.*
