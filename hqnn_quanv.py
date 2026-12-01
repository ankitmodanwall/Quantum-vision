
import torch
import torch.nn as nn
import torch.nn.functional as F
import pennylane as qml


# -----------------------------
# Configuration
# -----------------------------

N_QUBITS = 4
N_FILTERS = 4
IMAGE_SIZE = 14
PATCH_SIZE = 2

dev = qml.device("default.qubit", wires=N_QUBITS)


# -----------------------------
# Quantum Circuit
# -----------------------------

@qml.qnode(dev, interface="torch", diff_method="backprop")
def quanv_circuit(inputs, weights):

    # Encode 2x2 image patch
    qml.AngleEmbedding(
        inputs,
        wires=range(N_QUBITS),
        rotation="Y"
    )

    # Trainable quantum rotations
    for i in range(N_QUBITS):
        qml.RY(weights[i], wires=i)

    # Entanglement
    qml.CNOT(wires=[0, 1])
    qml.CNOT(wires=[1, 2])
    qml.CNOT(wires=[2, 3])

    # Measurements
    return [
        qml.expval(qml.PauliZ(i))
        for i in range(N_QUBITS)
    ]


# -----------------------------
# Quantum Convolution Layer
# -----------------------------

class QuantumLayer(nn.Module):

    def __init__(self):
        super().__init__()

        self.quantum_weights = nn.Parameter(
            0.01 * torch.randn(N_FILTERS, N_QUBITS)
        )

    def forward(self, x):

        batch_size = x.shape[0]

        # [B, 1, 14, 14] -> [B, 1, 7, 7, 2, 2]
        patches = x.unfold(2, PATCH_SIZE, PATCH_SIZE)
        patches = patches.unfold(3, PATCH_SIZE, PATCH_SIZE)

        # [B, 7, 7, 4]
        patches = patches.squeeze(1)
        patches = patches.contiguous().view(
            batch_size, 49, 4
        )

        filter_outputs = []

        for f in range(N_FILTERS):

            outputs = []

            for b in range(batch_size):

                patch_outputs = []

                for p in range(49):

                    result = quanv_circuit(
                        patches[b, p],
                        self.quantum_weights[f]
                    )

                    result = torch.stack([
                        torch.as_tensor(v).reshape(())
                        for v in result
                    ])

                    patch_outputs.append(result)

                outputs.append(torch.stack(patch_outputs))

            filter_outputs.append(torch.stack(outputs))

        # [B, 4, 49, 4]
        output = torch.stack(filter_outputs, dim=1)

        # [B, 4, 7, 7, 4] -> [B, 16, 7, 7]
        output = output.reshape(
            batch_size, 4, 7, 7, 4
        )

        output = output.permute(0, 1, 4, 2, 3)

        output = output.reshape(
            batch_size, 16, 7, 7
        )
        output = output.to(dtype=x.dtype)
        return output


# -----------------------------
# HQNN-Quanv Classifier
# -----------------------------

class HQNNQuanv(nn.Module):

    def __init__(self):
        super().__init__()

        self.quantum_layer = QuantumLayer()

        self.classifier = nn.Sequential(

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten(),

            nn.Linear(64, 10)
        )

    def forward(self, x):

        x = self.quantum_layer(x)

        x = self.classifier(x)

        return x
