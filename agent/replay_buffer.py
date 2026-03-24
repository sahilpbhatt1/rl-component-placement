"""Experience replay buffer for off-policy reinforcement learning.

Implements a circular (ring) buffer that stores transitions as
(state, action, reward, next_state, done) tuples and supports
uniform random sampling for minibatch SGD updates.
"""

import numpy as np
import torch
from typing import Tuple
from collections import deque


class ReplayBuffer:
    """
    Circular experience replay buffer with uniform sampling.

    Stores environment transitions and provides random minibatches for
    off-policy learning. Uses a deque with fixed maximum length so that
    the oldest transitions are automatically discarded when capacity is
    reached.

    Parameters
    ----------
    capacity : int
        Maximum number of transitions to store. When full, the oldest
        transition is overwritten. Default: 50000.
    device : torch.device
        Device to place sampled tensors on (e.g., 'cuda' or 'cpu').
    """

    def __init__(
        self, capacity: int = 50000, device: torch.device = torch.device("cpu")
    ):
        self.capacity = capacity
        self.device = device
        self.buffer: deque = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """
        Store a single transition in the buffer.

        Parameters
        ----------
        state : np.ndarray
            Observation before the action, shape (obs_dim,).
        action : int
            Action index taken by the agent.
        reward : float
            Scalar reward received after taking the action.
        next_state : np.ndarray
            Observation after the action, shape (obs_dim,).
        done : bool
            Whether the episode terminated after this transition.
        """
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """
        Sample a uniformly random minibatch of transitions.

        Parameters
        ----------
        batch_size : int
            Number of transitions to sample. Must be <= len(self).

        Returns
        -------
        states : torch.Tensor
            Shape (batch_size, obs_dim), dtype float32.
        actions : torch.Tensor
            Shape (batch_size,), dtype int64.
        rewards : torch.Tensor
            Shape (batch_size,), dtype float32.
        next_states : torch.Tensor
            Shape (batch_size, obs_dim), dtype float32.
        dones : torch.Tensor
            Shape (batch_size,), dtype float32 (0.0 or 1.0).
        """
        indices = np.random.choice(len(self.buffer), size=batch_size, replace=False)

        states, actions, rewards, next_states, dones = [], [], [], [], []
        for idx in indices:
            s, a, r, ns, d = self.buffer[idx]
            states.append(s)
            actions.append(a)
            rewards.append(r)
            next_states.append(ns)
            dones.append(float(d))

        return (
            torch.FloatTensor(np.array(states)).to(self.device),
            torch.LongTensor(np.array(actions)).to(self.device),
            torch.FloatTensor(np.array(rewards)).to(self.device),
            torch.FloatTensor(np.array(next_states)).to(self.device),
            torch.FloatTensor(np.array(dones)).to(self.device),
        )

    def __len__(self) -> int:
        """Return the current number of stored transitions."""
        return len(self.buffer)
