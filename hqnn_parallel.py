
import torch
import torch.nn as nn
import torch.nn.functional as F
import pennylane as qml

# Quantum configuration
N_QUBITS = 5
N_CIRCUITS = 4
N_LAYERS = 3

dev = qml.device("default.qubit", wires=N_QUBITS)


# Quantum circuit
@qml.qnode(dev, interface="torch", diff_method="parameter-shift")
def parallel_qnode(inputs, weights):

    qml.AngleEmbedding(
        inputs,
        wires=range(N_QUBITS),
        rotation="X"
    )

    qml.StronglyEntanglingLayers(
        weights,
        wires=range(N_QUBITS)
    )

    return [
        qml.expval(qml.PauliY(i))
        for i in range(N_QUBITS)
    ]


# Quantum layer
class ParallelQuantumLayer(nn.Module):

    def __init__(self):
        super().__init__()

        self.weights = nn.Parameter(
            0.01 * torch.randn(
                N_CIRCUITS,
                N_LAYERS,
                N_QUBITS,
                3
            )
        )

    def forward(self, x):

        batch_outputs = []

        for sample in x:
            circuit_outputs = []

            for i in range(N_CIRCUITS):

                start = i * N_QUBITS
                end = start + N_QUBITS

                inputs = sample[start:end]

                output = parallel_qnode(
                    inputs,
                    self.weights[i]
                )

                circuit_outputs.append(torch.stack(output))

            batch_outputs.append(
                torch.cat(circuit_outputs)
            )

        return torch.stack(batch_outputs).to(
            dtype=x.dtype,
            device=x.device
        )


# HQNN-Parallel model
class HQNNParallel(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)

        self.pool = nn.MaxPool2d(2, 2)

        self.feature_layer = nn.Sequential(
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 20)
        )

        self.quantum_layer = ParallelQuantumLayer()

        self.classifier = nn.Linear(20, 10)

    def forward(self, x):

        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))

        x = torch.flatten(x, 1)

        x = self.feature_layer(x)

        x = self.quantum_layer(x)

        x = self.classifier(x)

        return x
