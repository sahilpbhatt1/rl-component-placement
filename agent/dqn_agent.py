"""Deep Q-Network (DQN) agent with action masking for constrained environments.

Implements a standard DQN with the following key design decisions tailored
for the component placement MDP:

- **LayerNorm Q-network**: Stabilizes training on observations that aggregate
  heterogeneous feature types (binary grids, normalized indices, one-hot
  encodings, adjacency matrices) across different numerical scales.
- **Action masking**: Q-values for infeasible actions (occupied grid cells)
  are set to -∞ during exploitation, and exploration samples only from valid
  actions. This is a standard technique in constrained RL and is directly
  applicable to EDA problems where design rule constraints (DRC) make many
  placements physically impossible.
- **Hard target updates**: The target network is synchronized with the policy
  network at fixed intervals for stable TD targets.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import List, Optional


class QNetwork(nn.Module):
    """
    Feedforward Q-value network with LayerNorm stabilization.

    Architecture: input → 512 (LayerNorm → ReLU) → 512 (LayerNorm → ReLU)
                  → 256 (ReLU) → output

    LayerNorm is applied after the first two linear layers to stabilize
    training when the observation vector concatenates features of different
    types and scales — binary occupancy values, normalized component indices,
    one-hot encodings, and adjacency entries. Without normalization, the
    varying magnitudes can destabilize early training. This is a deliberate
    architectural choice for environments with composite observation spaces.

    Parameters
    ----------
    input_dim : int
        Dimension of the flat observation vector.
    output_dim : int
        Number of discrete actions (grid_size²).
    """

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 512)
        self.ln1 = nn.LayerNorm(512)
        self.fc2 = nn.Linear(512, 512)
        self.ln2 = nn.LayerNorm(512)
        self.fc3 = nn.Linear(512, 256)
        self.fc4 = nn.Linear(256, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass computing Q-values for all actions.

        Parameters
        ----------
        x : torch.Tensor
            Observation batch of shape (batch_size, input_dim).

        Returns
        -------
        q_values : torch.Tensor
            Shape (batch_size, output_dim). Q(s, a) estimates for each action.
        """
        x = F.relu(self.ln1(self.fc1(x)))
        x = F.relu(self.ln2(self.fc2(x)))
        x = F.relu(self.fc3(x))
        return self.fc4(x)


class DQNAgent:
    """
    DQN agent with action masking, constrained epsilon-greedy, and hard target updates.

    Parameters
    ----------
    obs_dim : int
        Dimension of the flat observation vector from the environment.
    action_dim : int
        Number of discrete actions (grid_size²).
    lr : float
        Learning rate for the Adam optimizer. Default: 3e-4.
    gamma : float
        Discount factor γ for future rewards. Default: 0.99.
    epsilon_start : float
        Initial exploration probability. Default: 1.0.
    epsilon_end : float
        Final exploration probability after decay. Default: 0.05.
    epsilon_decay_steps : int
        Number of agent steps over which ε decays linearly from
        epsilon_start to epsilon_end. Default: 60000.
    target_update_freq : int
        Number of agent steps between hard target network updates
        (full weight copy from policy → target). Default: 1000.
    batch_size : int
        Minibatch size for replay-based SGD updates. Default: 128.
    device : str
        PyTorch device string ('cpu' or 'cuda'). Default: 'cpu'.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        lr: float = 3e-4,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_steps: int = 60000,
        target_update_freq: int = 1000,
        batch_size: int = 128,
        device: str = "cpu",
    ):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_steps = epsilon_decay_steps
        self.target_update_freq = target_update_freq
        self.batch_size = batch_size
        self.device = torch.device(device)

        # Policy network (online): updated via gradient descent each step
        self.policy_net = QNetwork(obs_dim, action_dim).to(self.device)

        # Target network: a periodically synchronized copy of the policy
        # network used to compute stable TD targets. Not trained directly.
        self.target_net = QNetwork(obs_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.step_count = 0

    @property
    def epsilon(self) -> float:
        """Current ε under linear decay: ε_start → ε_end over epsilon_decay_steps."""
        progress = min(1.0, self.step_count / max(self.epsilon_decay_steps, 1))
        return self.epsilon_start + progress * (self.epsilon_end - self.epsilon_start)

    def select_action(self, state: np.ndarray, valid_actions: List[int]) -> int:
        """
        Select an action using ε-greedy exploration with action masking.

        Exploration (probability ε):
            Sample uniformly from valid_actions only, ensuring the agent
            never explores infeasible placements.

        Exploitation (probability 1 - ε):
            Compute Q-values for all actions from the policy network, then
            apply ACTION MASKING: set Q(s, a) = -∞ for all invalid actions
            before taking the argmax. This guarantees the greedy action is
            always feasible and prevents the network from wasting capacity
            learning to avoid obviously illegal moves. Action masking is a
            standard technique in constrained RL (Huang et al., 2020) and
            is directly applicable to semiconductor layout problems where
            design rule constraints forbid certain placements.

        Parameters
        ----------
        state : np.ndarray
            Current observation of shape (obs_dim,).
        valid_actions : list of int
            Indices of currently feasible actions (unoccupied grid cells).

        Returns
        -------
        action : int
            Selected action index.
        """
        self.step_count += 1

        if np.random.random() < self.epsilon:
            # Exploration: uniform random over valid actions only
            return int(np.random.choice(valid_actions))

        # Exploitation: Q-value argmax with action masking
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor).squeeze(0)  # (action_dim,)

            # ACTION MASKING: invalid actions get Q = -∞ so argmax ignores them
            mask = torch.full(
                (self.action_dim,), float("-inf"), device=self.device
            )
            for a in valid_actions:
                mask[a] = 0.0
            masked_q = q_values + mask

            return int(masked_q.argmax().item())

    def learn(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_states: torch.Tensor,
        dones: torch.Tensor,
    ) -> float:
        """
        Perform one gradient step on the DQN Bellman (TD) loss.

        Implements the standard DQN update:
            Q_target = r + γ · max_{a'} Q_target_net(s', a') · (1 - done)
            Loss = SmoothL1Loss(Q_policy(s, a), Q_target)

        Huber (smooth L1) loss is used instead of MSE for robustness to
        outlier transitions that produce large reward magnitudes (e.g.,
        terminal bonuses of ±50).

        Parameters
        ----------
        states : torch.Tensor
            Shape (batch_size, obs_dim), float32.
        actions : torch.Tensor
            Shape (batch_size,), int64.
        rewards : torch.Tensor
            Shape (batch_size,), float32.
        next_states : torch.Tensor
            Shape (batch_size, obs_dim), float32.
        dones : torch.Tensor
            Shape (batch_size,), float32 (0.0 or 1.0).

        Returns
        -------
        loss_value : float
            Scalar Huber loss for logging.
        """
        # Q(s, a) from the policy network: index into action dimension
        q_values = self.policy_net(states)  # (batch, action_dim)
        q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)  # (batch,)

        # TD target from the frozen target network
        # max_{a'} Q_target(s', a') provides a stable bootstrap value
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(dim=1)[0]  # (batch,)
            td_targets = rewards + self.gamma * next_q_values * (1.0 - dones)

        # Huber loss: smooth L1, robust to large reward outliers
        loss = F.smooth_l1_loss(q_values, td_targets)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for additional training stability
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        # Hard target update: full weight copy at fixed intervals
        if self.step_count % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return loss.item()

    def save(self, path: str) -> None:
        """
        Save a checkpoint of the agent's learnable state.

        Saves the policy network weights, optimizer state, and current step
        count (needed to restore the epsilon schedule).

        Parameters
        ----------
        path : str
            Output file path (e.g., 'results/best_model.pt').
        """
        torch.save(
            {
                "policy_net_state_dict": self.policy_net.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "step_count": self.step_count,
            },
            path,
        )

    def load(self, path: str) -> None:
        """
        Load an agent checkpoint and synchronize the target network.

        Parameters
        ----------
        path : str
            Path to a saved checkpoint .pt file.
        """
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.policy_net.load_state_dict(checkpoint["policy_net_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.step_count = checkpoint["step_count"]
        # Synchronize target network with the loaded policy
        self.target_net.load_state_dict(self.policy_net.state_dict())
