import torch
import torch.nn as nn
import torch.nn.functional as F

class GestureCNN(nn.Module):
    def __init__(self, num_classes=3):
        super(GestureCNN, self).__init__()
        # Input will be a 64x64 Grayscale image
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        
        # After two max pools, 64x64 -> 32x32 -> 16x16
        self.fc1 = nn.Linear(32 * 16 * 16, 64)
        self.fc2 = nn.Linear(64, num_classes) # Classes: 0 (Open Hand), 1 (Pinch), 2 (Fist)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 32 * 16 * 16) # Flatten
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x
