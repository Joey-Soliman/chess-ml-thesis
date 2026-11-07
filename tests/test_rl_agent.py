import torch
import torch.nn as nn

from rl_agent import DQNAgent, ReplayBuffer, Transition


class FixedQNetwork(nn.Module):
    """A tiny network that returns predetermined Q-values for every state."""

    def __init__(self, values):
        super().__init__()
        self.values = nn.Parameter(torch.tensor(values, dtype=torch.float32))

    def forward(self, states):
        return self.values.unsqueeze(0).expand(states.shape[0], -1)


def make_transition(done=False):
    return Transition(
        state=torch.zeros(13, 8, 8),
        action=0,
        reward=0.2,
        next_state=None if done else torch.ones(13, 8, 8),
        done=done,
        next_legal_action_indices=(0, 1),
    )


def make_agent(double_dqn):
    agent = DQNAgent(
        num_moves=3,
        device=torch.device("cpu"),
        double_dqn=double_dqn,
    )
    # Policy prefers action 0; target prefers action 1. This deliberately
    # separates Double DQN's selection/evaluation from standard DQN's max.
    agent.policy_net = FixedQNetwork([10.0, 2.0, 100.0])
    agent.target_net = FixedQNetwork([1.0, 5.0, 100.0])
    return agent


def test_standard_dqn_uses_maximum_legal_target_value():
    agent = make_agent(double_dqn=False)

    value = agent._next_state_value(make_transition())

    # Action 2 has the largest value but is masked as illegal. Of legal actions
    # 0 and 1, the target network's maximum is 5 at action 1.
    assert value.item() == 5.0


def test_double_dqn_selects_with_policy_and_evaluates_with_target():
    agent = make_agent(double_dqn=True)

    value = agent._next_state_value(make_transition())

    # Policy selects legal action 0 (value 10), then target evaluates that same
    # action as 1. Standard DQN would instead return target's maximum, 5.
    assert value.item() == 1.0


def test_terminal_transition_has_no_bootstrap_value():
    agent = make_agent(double_dqn=True)

    value = agent._next_state_value(make_transition(done=True))

    assert value.item() == 0.0


def test_batched_targets_match_dqn_and_double_dqn_definitions():
    live = make_transition(done=False)
    terminal = make_transition(done=True)

    standard_values = make_agent(double_dqn=False)._next_state_values(
        [live, terminal]
    )
    double_values = make_agent(double_dqn=True)._next_state_values(
        [live, terminal]
    )

    assert standard_values.tolist() == [5.0, 0.0]
    assert double_values.tolist() == [1.0, 0.0]


def test_replay_buffer_stores_complete_detached_transition():
    buffer = ReplayBuffer(capacity=2, seed=42)
    state = torch.zeros(13, 8, 8, requires_grad=True)
    next_state = torch.ones(13, 8, 8, requires_grad=True)

    buffer.push(state, 7, 0.2, next_state, False, [1, 2, 3])
    stored = buffer.sample(1)[0]

    assert stored.action == 7
    assert stored.reward == 0.2
    assert stored.done is False
    assert stored.next_legal_action_indices == (1, 2, 3)
    assert stored.state.requires_grad is False
    assert stored.next_state is not None
    assert stored.next_state.requires_grad is False
