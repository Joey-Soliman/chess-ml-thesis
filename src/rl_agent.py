"""DQN and Double DQN agents for the multi-step chess puzzle environment."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.optim as optim

from model import ChessCNN


@dataclass(frozen=True)
class Transition:
    """One temporal transition used by Q-learning."""

    state: torch.Tensor
    action: int
    reward: float
    next_state: torch.Tensor | None
    done: bool
    next_legal_action_indices: tuple[int, ...]


class ReplayBuffer:
    """Fixed-size replay memory with reproducible random sampling."""

    def __init__(self, capacity: int = 50_000, seed: int = 42) -> None:
        self.buffer: deque[Transition] = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def push(
        self,
        state: torch.Tensor,
        action: int,
        reward: float,
        next_state: torch.Tensor | None,
        done: bool,
        next_legal_action_indices: list[int] | tuple[int, ...],
    ) -> None:
        # Store CPU tensors detached from the training graph. This keeps replay
        # memory independent of GPU lifetime and avoids retaining autograd data.
        transition = Transition(
            state=state.detach().cpu(),
            action=action,
            reward=reward,
            next_state=None if next_state is None else next_state.detach().cpu(),
            done=done,
            next_legal_action_indices=tuple(next_legal_action_indices),
        )
        self.buffer.append(transition)

    def sample(self, batch_size: int) -> list[Transition]:
        return self.rng.sample(list(self.buffer), batch_size)

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent:
    """A legal-action-masked DQN, optionally using Double DQN targets.

    Standard DQN chooses and evaluates the next action with the target network.
    Double DQN chooses it with the policy network but evaluates that choice with
    the target network. Everything else is deliberately shared so the thesis
    comparison isolates that algorithmic difference.
    """

    def __init__(
        self,
        num_moves: int,
        device: torch.device,
        *,
        lr: float = 0.001,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.99985,
        replay_capacity: int = 50_000,
        double_dqn: bool = False,
        seed: int = 42,
    ) -> None:
        self.num_moves = num_moves
        self.device = device
        self.gamma = gamma
        self.double_dqn = double_dqn
        self.rng = random.Random(seed)

        self.policy_net = ChessCNN(num_moves).to(device)
        self.target_net = ChessCNN(num_moves).to(device)
        self.update_target_network()
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.criterion = nn.SmoothL1Loss()
        self.replay_buffer = ReplayBuffer(capacity=replay_capacity, seed=seed)

        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

    def update_target_network(self) -> None:
        """Copy current policy weights into the stable target network."""

        self.target_net.load_state_dict(self.policy_net.state_dict())

    def select_action(
        self,
        state: torch.Tensor,
        legal_action_indices: list[int],
        *,
        explore: bool = True,
    ) -> int:
        """Choose an epsilon-greedy action from only the legal move indices."""

        if not legal_action_indices:
            raise ValueError("No vocabulary-covered legal actions are available")

        if explore and self.rng.random() < self.epsilon:
            return self.rng.choice(legal_action_indices)

        self.policy_net.eval()
        with torch.no_grad():
            q_values = self.policy_net(state.unsqueeze(0).to(self.device)).squeeze(0)
            legal_tensor = torch.tensor(
                legal_action_indices,
                dtype=torch.long,
                device=self.device,
            )
            best_legal_position = torch.argmax(q_values[legal_tensor]).item()
            return legal_tensor[best_legal_position].item()

    def _next_state_value(self, transition: Transition) -> torch.Tensor:
        """Calculate the masked bootstrap value for one nonterminal transition."""

        if transition.done or transition.next_state is None:
            return torch.tensor(0.0, device=self.device)
        if not transition.next_legal_action_indices:
            return torch.tensor(0.0, device=self.device)

        next_state = transition.next_state.unsqueeze(0).to(self.device)
        legal_tensor = torch.tensor(
            transition.next_legal_action_indices,
            dtype=torch.long,
            device=self.device,
        )

        if self.double_dqn:
            # Double DQN decouples action selection from action evaluation.
            policy_values = self.policy_net(next_state).squeeze(0)
            best_legal_position = torch.argmax(policy_values[legal_tensor])
            selected_action = legal_tensor[best_legal_position]
            return self.target_net(next_state).squeeze(0)[selected_action]

        # Standard DQN performs both selection and evaluation with target Q.
        target_values = self.target_net(next_state).squeeze(0)
        return torch.max(target_values[legal_tensor])

    def _next_state_values(self, batch: list[Transition]) -> torch.Tensor:
        """Calculate bootstrap values for a batch with one network pass.

        Legal masks have different lengths, so action reduction remains a
        short per-row loop, but the expensive CNN inference is vectorized.
        """

        values = torch.zeros(len(batch), dtype=torch.float32, device=self.device)
        active = [
            (batch_index, transition)
            for batch_index, transition in enumerate(batch)
            if not transition.done
            and transition.next_state is not None
            and transition.next_legal_action_indices
        ]
        if not active:
            return values

        next_states = torch.stack(
            [transition.next_state for _, transition in active]
        ).to(self.device)
        target_q = self.target_net(next_states)
        policy_q = self.policy_net(next_states) if self.double_dqn else None

        for active_index, (batch_index, transition) in enumerate(active):
            legal_tensor = torch.tensor(
                transition.next_legal_action_indices,
                dtype=torch.long,
                device=self.device,
            )
            if self.double_dqn:
                best_position = torch.argmax(policy_q[active_index, legal_tensor])
                selected_action = legal_tensor[best_position]
                values[batch_index] = target_q[active_index, selected_action]
            else:
                values[batch_index] = torch.max(
                    target_q[active_index, legal_tensor]
                )

        return values

    def optimize(self, batch_size: int = 64) -> float | None:
        """Perform one temporal-difference update from replay memory."""

        if len(self.replay_buffer) < batch_size:
            return None

        batch = self.replay_buffer.sample(batch_size)
        states = torch.stack([item.state for item in batch]).to(self.device)
        actions = torch.tensor(
            [item.action for item in batch],
            dtype=torch.long,
            device=self.device,
        )
        rewards = torch.tensor(
            [item.reward for item in batch],
            dtype=torch.float32,
            device=self.device,
        )

        self.policy_net.train()
        predicted_q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Target-network values must never receive gradients.
        with torch.no_grad():
            next_values = self._next_state_values(batch)
            target_q = rewards + self.gamma * next_values

        loss = self.criterion(predicted_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping reduces occasional unstable updates from sparse,
        # high-variance puzzle rewards.
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        return loss.item()
