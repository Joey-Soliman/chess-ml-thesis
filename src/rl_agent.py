# src/rl_agent.py

import random
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim

from model import ChessCNN


class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward):
        self.buffer.append((state, action, reward))

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    def __init__(
        self,
        num_moves,
        device,
        lr=0.001,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay = 0.99985,
    ):
        self.num_moves = num_moves
        self.device = device

        self.policy_net = ChessCNN(num_moves).to(device)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.criterion = nn.MSELoss()

        self.replay_buffer = ReplayBuffer()

        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

    def select_action(self, state, legal_action_indices):
        if len(legal_action_indices) == 0:
            return random.randrange(self.num_moves)

        if random.random() < self.epsilon:
            return random.choice(legal_action_indices)

        self.policy_net.eval()

        with torch.no_grad():
            state = state.unsqueeze(0).to(self.device)
            q_values = self.policy_net(state).squeeze(0)

            legal_indices_tensor = torch.tensor(
                legal_action_indices,
                dtype=torch.long,
                device=self.device,
            )

            legal_q_values = q_values[legal_indices_tensor]
            best_legal_index = torch.argmax(legal_q_values).item()

            action = legal_indices_tensor[best_legal_index].item()

        return action

    def optimize(self, batch_size=64):
        if len(self.replay_buffer) < batch_size:
            return None

        batch = self.replay_buffer.sample(batch_size)

        states = torch.stack([item[0] for item in batch]).to(self.device)
        actions = torch.tensor([item[1] for item in batch], dtype=torch.long).to(self.device)
        rewards = torch.tensor([item[2] for item in batch], dtype=torch.float32).to(self.device)

        self.policy_net.train()

        q_values = self.policy_net(states)
        selected_q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        target_q_values = rewards

        loss = self.criterion(selected_q_values, target_q_values)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        return loss.item()