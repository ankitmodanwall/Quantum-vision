
import torch
from torchvision import datasets, transforms
from classical_cnn import CNN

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

model = CNN().to(device)

checkpoint = torch.load(
    "models/classical_cnn.pth",
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint)
model.eval()

image, actual_label = test_dataset[0]

with torch.no_grad():
    output = model(image.unsqueeze(0))
    probabilities = torch.softmax(output, dim=1)
    predicted_label = output.argmax(dim=1).item()
    confidence = probabilities[0][predicted_label].item() * 100

print("Actual Digit:", actual_label)
print("Predicted Digit:", predicted_label)
print(f"Confidence: {confidence:.2f}%")
