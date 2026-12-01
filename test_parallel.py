
import torch
from torchvision import datasets, transforms
from hqnn_parallel import HQNNParallel
import time

device = torch.device("cpu")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

model = HQNNParallel().to(device)

checkpoint = torch.load(
    "models/hqnn_parallel_1000.pth",
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint, strict=True)
model.eval()

image, actual_label = test_dataset[0]
image = image.unsqueeze(0).to(device)

start = time.time()

with torch.no_grad():
    output = model(image)
    probabilities = torch.softmax(output, dim=1)
    predicted_label = output.argmax(dim=1).item()
    confidence = probabilities[0, predicted_label].item() * 100

inference_time = time.time() - start

print("Actual Digit:", actual_label)
print("Predicted Digit:", predicted_label)
print(f"Confidence: {confidence:.2f}%")
print(f"Inference Time: {inference_time:.2f} seconds")
