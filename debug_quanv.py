
import torch
import torchvision
import torchvision.transforms as transforms

from pathlib import Path
from hqnn_quanv import HQNNQuanv

# Configuration
BASE_DIR = Path(__file__).resolve().parent
DEVICE = torch.device("cpu")

# Load model
model = HQNNQuanv().to(DEVICE)

checkpoint = torch.load(
    BASE_DIR / "models" / "hqnn_quanv_14x14.pth",
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint, strict=True)
model.eval()

# MNIST test dataset
transform = transforms.Compose([
    transforms.Resize((14, 14)),
    transforms.ToTensor()
])

dataset = torchvision.datasets.MNIST(
    root=str(BASE_DIR / "data"),
    train=False,
    download=True,
    transform=transform
)

print("\n========== QUANV DEBUGGING ==========")

all_outputs = []
all_predictions = []

with torch.inference_mode():

    for index in range(10):

        image, label = dataset[index]
        image = image.unsqueeze(0).to(DEVICE)

        # Quantum layer output
        quantum_features = model.quantum_layer(image)

        # Final model output
        output = model(image)

        probabilities = torch.softmax(output, dim=1)

        prediction = output.argmax(dim=1).item()

        all_outputs.append(output.squeeze(0))
        all_predictions.append(prediction)

        print(f"\nImage: {index + 1}")
        print(f"Actual: {label}")
        print(f"Predicted: {prediction}")
        print(
            "Confidence:",
            f"{probabilities.max().item() * 100:.2f}%"
        )
        print(
            "Quantum feature mean:",
            quantum_features.mean().item()
        )
        print(
            "Quantum feature std:",
            quantum_features.std().item()
        )
        print(
            "Output logits:",
            output.squeeze(0).tolist()
        )

# Compare model output variation
outputs = torch.stack(all_outputs)

print("\n========== SUMMARY ==========")

print("Unique predictions:", sorted(set(all_predictions)))

print(
    "Output standard deviation:",
    outputs.std(dim=0).mean().item()
)

print(
    "Quantum weights:",
    model.quantum_layer.quantum_weights.detach()
)
print("\n========== CLASSIFIER PARAMETER CHECK ==========")

print("\nFinal layer bias:")
print(model.classifier[7].bias.detach())

print("\nFinal layer weight norms:")
print(
    torch.norm(
        model.classifier[7].weight.detach(),
        dim=1
    )
)

print("\nQuantum weights:")
print(model.quantum_layer.quantum_weights.detach())

print("\nClassifier layer structure:")
print(model.classifier)

print("\n========== CLASSIFIER FEATURE DEBUG ==========")

with torch.inference_mode():

    for index in range(5):

        image, label = dataset[index]
        image = image.unsqueeze(0).to(DEVICE)

        quantum_features = model.quantum_layer(image)

        x = model.classifier[0](quantum_features)
        x = model.classifier[1](x)
        x = model.classifier[2](x)
        x = model.classifier[3](x)
        x = model.classifier[4](x)
        x = model.classifier[5](x)
        x = model.classifier[6](x)

        print(f"\nImage {index + 1}, Actual digit: {label}")
        print("Classifier input shape:", x.shape)
        print("Feature mean:", x.mean().item())
        print("Feature std:", x.std().item())
        print("Feature min:", x.min().item())
        print("Feature max:", x.max().item())
print("\nDebugging completed.")
