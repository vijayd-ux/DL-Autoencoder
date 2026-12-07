# DL- Convolutional Autoencoder for Image Denoising

## AIM
To develop a convolutional autoencoder for image denoising application.

## Problem Statement and Dataset


## DESIGN STEPS
### STEP 1: 

Import required libraries.

### STEP 2: 

Load and normalize MNIST dataset.

### STEP 3: 

Add random noise to images.

### STEP 4: 

Define encoder and decoder layers.

### STEP 5: 

Train the autoencoder using MSE loss and Adam optimizer.

### STEP 6: 

Display original, noisy and denoised images.

## PROGRAM

### Name: VIJAY D

### Register Number: 212225230300

```python
# Autoencoder for Image Denoising using PyTorch

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from torchsummary import summary
# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Transform: Normalize and convert to tensor
transform = transforms.Compose([
    transforms.ToTensor()
])
# Load MNIST dataset
dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
# Add noise to images
def add_noise(inputs, noise_factor=0.5):
    noisy = inputs + noise_factor * torch.randn_like(inputs)
    return torch.clamp(noisy, 0., 1.)
# Define Autoencoder
class DenoisingAutoencoder(nn.Module):
    def __init__(self):

      super(DenoisingAutoencoder, self).__init__()

      # Encoder
      self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU()
        )

      # Decoder
      self.decoder = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 28 * 28),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = x.view(-x.size(0), 28 * 28) if False else x.view(x.size(0), -1)
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        decoded = decoded.view(-1, 1, 28, 28)
        return decoded
# Initialize model, loss function and optimizer
model = DenoisingAutoencoder().to(device)

criterion = nn.MSELoss()

optimizer = optim.Adam(model.parameters(), lr=0.001)
# Print model summary
summary(model, input_size=(1, 28, 28))
# Train the autoencoder
def train(model, loader, criterion, optimizer, epochs=5):

 for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for images, _ in loader:

            images = images.to(device)

            # Add noise
            noisy_images = add_noise(images)

            # Forward pass
            outputs = model(noisy_images)

            # Calculate loss using original images
            loss = criterion(outputs, images)

            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(loader):.4f}")
# Evaluate and visualize
def visualize_denoising(model, loader, num_images=10):
    model.eval()
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)
            noisy_images = add_noise(images).to(device)
            outputs = model(noisy_images)
            break

    images = images.cpu().numpy()
    noisy_images = noisy_images.cpu().numpy()
    outputs = outputs.cpu().numpy()

    print("Name:                   ")
    print("Register Number:                  ")
    plt.figure(figsize=(18, 6))
    for i in range(num_images):
        # Original
        ax = plt.subplot(3, num_images, i + 1)
        plt.imshow(images[i].squeeze(), cmap='gray')
        ax.set_title("Original")
        plt.axis("off")

        # Noisy
        ax = plt.subplot(3, num_images, i + 1 + num_images)
        plt.imshow(noisy_images[i].squeeze(), cmap='gray')
        ax.set_title("Noisy")
        plt.axis("off")

        # Denoised
        ax = plt.subplot(3, num_images, i + 1 + 2 * num_images)
        plt.imshow(outputs[i].squeeze(), cmap='gray')
        ax.set_title("Denoised")
        plt.axis("off")

    plt.tight_layout()
    plt.show()
train(model, train_loader, criterion, optimizer, epochs=5)

visualize_denoising(model, test_loader)

```

### OUTPUT

### Model Summary
<img width="419" height="332" alt="image" src="https://github.com/user-attachments/assets/9b5e6faa-d4d5-4807-b85f-85f4ca21cb36" />


### Training loss

Epoch [1/5], Loss: 0.0680
Epoch [2/5], Loss: 0.0451
Epoch [3/5], Loss: 0.0362
Epoch [4/5], Loss: 0.0330
Epoch [5/5], Loss: 0.0307

## Original vs Noisy Vs Reconstructed Image
Name: VIJAY D          
Register Number: 212225230300


<img width="1789" height="589" alt="image" src="https://github.com/user-attachments/assets/5bc4f6ca-c1a3-40b0-a80e-81d82e70cdf8" />


## RESULT
Thus, a Denoising Autoencoder was implemented using PyTorch and trained to remove noise from MNIST images.
