import torch
import torchvision
import torchvision.transforms as transforms
import time

from hqnn_quanv import HQNNQuanv

# Device
device = torch.device("cpu")

# Load model
model = HQNNQuanv().to(device)

checkpoint = torch.load(
    "models/hqnn_quanv_14x14.pth",
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint, strict=True)
model.eval()

print("HQNN-Quanv checkpoint loaded successfully!")

# MNIST preprocessing: resize to 14x14
transform = transforms.Compose([
    transforms.Resize((14, 14)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])
# Load MNIST test dataset
test_dataset = torchvision.datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

# Select first test image
image, actual_label = test_dataset[0]
image = image.unsqueeze(0).to(device)

# Prediction
start_time = time.time()

with torch.no_grad():
    output = model(image)
    probabilities = torch.softmax(output, dim=1)
    confidence, predicted = torch.max(probabilities, 1)

inference_time = time.time() - start_time

print("\n========== HQNN-QUANV PREDICTION ==========")
print("Actual digit:", actual_label)
print("Predicted digit:", predicted.item())
print("Confidence: {:.2f}%".format(confidence.item() * 100))
print("Inference time: {:.2f} seconds".format(inference_time))