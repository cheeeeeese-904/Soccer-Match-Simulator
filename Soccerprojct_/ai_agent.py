import torch
import torch.nn as nn
import torch.optim as optim
import random

# =====================
# Neural Network
# =====================

class SoccerNet(nn.Module):
    def __init__(self, input_size=5, output_size=4):
        super(SoccerNet, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(8, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 5)
        )

    def forward(self, x):
        return self.model(x)


# Create network
net = SoccerNet()

# Training settings
optimizer = optim.Adam(net.parameters(), lr=0.001)
loss_fn = nn.MSELoss()

# Exploration settings
epsilon = 1.0
epsilon_min = 0.05
epsilon_decay = 0.995

gamma = 0.99


# =====================
# Choose Action
# =====================

def choose_action(state):
    global epsilon

    # Random action (explore)
    if random.random() < epsilon:
        return random.randint(0, 3)

    # Best action (exploit)
    state_tensor = torch.FloatTensor(state)
    with torch.no_grad():
        q_values = net(state_tensor)

    return torch.argmax(q_values).item()


# =====================
# Train Function
# =====================

def train(state, action, reward, next_state, done):
    global epsilon

    state_tensor = torch.FloatTensor(state)
    next_state_tensor = torch.FloatTensor(next_state)

    # Current Q values
    q_values = net(state_tensor)

    # Next Q values
    with torch.no_grad():
        next_q_values = net(next_state_tensor)

    # Target
    target = q_values.clone().detach()

    if done:
        target[action] = reward
    else:
        target[action] = reward + gamma * torch.max(next_q_values).item()

    # Train
    loss = loss_fn(q_values, target)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Decay exploration
    if epsilon > epsilon_min:
        epsilon *= epsilon_decay


# =====================
# Save / Load
# =====================

def save_model():
    torch.save(net.state_dict(), "soccer_ai.pth")

def load_model():
    net.load_state_dict(torch.load("soccer_ai.pth"))
    net.eval()
