import torch
import torch.nn as nn
import torch.nn.functional as F

class ChessCNN(nn.Module):
    def __init__(self, num_moves):
        super(ChessCNN, self).__init__()

        # Input: (13, 8, 8)
        self.conv1 = nn.Conv2d(13, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)

        # Fully connected layers
        self.fc1 = nn.Linear(128 * 8 * 8, 512)
        self.fc2 = nn.Linear(512, num_moves)


    def forward(self, x):
        # x: (batch_size, 13, 8, 8)

        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))

        x = x.view(x.size(0), -1)  # flatten

        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x  # raw logits


if __name__ == "__main__":
    num_moves = 3000  # example

    model = ChessCNN(num_moves)

    dummy_input = torch.randn(1, 13, 8, 8)
    output = model(dummy_input)

    print("Output shape:", output.shape)