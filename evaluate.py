"""Standalone evaluation script for the DQN component placement agent.

Loads a saved checkpoint and evaluates over N episodes, comparing the learned
policy against greedy nearest-neighbor and random baselines using identical
environment seeds for fair comparison.

Usage:
    python evaluate.py --model_path results/best_model.pt --episodes 200
"""

import argparse
import numpy as np
import torch
from tqdm import tqdm

from environment.placement_env import ComponentPlacementEnv
from agent.dqn_agent import DQNAgent


# ======================================================================
# Evaluation helpers (self-contained for standalone use)
# ======================================================================


def rl_episode(env: ComponentPlacementEnv, agent: DQNAgent, seed: int = None):
    """
    Run one evaluation episode with pure exploitation (ε = 0).

    Action masking is applied: Q-values for occupied cells are set to -∞
    before taking the argmax. This function does not modify the agent's
    internal step count.

    Parameters
    ----------
    env : ComponentPlacementEnv
    agent : DQNAgent
    seed : int, optional

    Returns
    -------
    total_reward : float
    wire_length : float
    episode_length : int
    """
    state, info = env.reset(seed=seed)
    total_reward = 0.0
    steps = 0

    while True:
        valid_actions = env.get_valid_actions()

        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(agent.device)
            q_values = agent.policy_net(state_t).squeeze(0)
            mask = torch.full(
                (agent.action_dim,), float("-inf"), device=agent.device
            )
            for a in valid_actions:
                mask[a] = 0.0
            action = int((q_values + mask).argmax().item())

        state, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        if terminated or truncated:
            break

    return total_reward, env.get_wire_length(), steps


def greedy_episode(env: ComponentPlacementEnv, seed: int = None):
    """
    Run one episode with a myopic greedy heuristic that minimizes
    incremental wire length at each step.

    Parameters
    ----------
    env : ComponentPlacementEnv
    seed : int, optional

    Returns
    -------
    total_reward : float
    wire_length : float
    episode_length : int
    """
    state, info = env.reset(seed=seed)
    total_reward = 0.0
    steps = 0

    while True:
        valid_actions = env.get_valid_actions()
        best_action = valid_actions[0]
        best_delta = float("inf")

        for action in valid_actions:
            row = action // env.grid_size
            col = action % env.grid_size
            delta = 0.0
            for (ei, ej) in env.edges:
                if ei == env.current_component and ej in env.component_positions:
                    rj, cj = env.component_positions[ej]
                    delta += abs(row - rj) + abs(col - cj)
                elif ej == env.current_component and ei in env.component_positions:
                    ri, ci = env.component_positions[ei]
                    delta += abs(row - ri) + abs(col - ci)
            if delta < best_delta:
                best_delta = delta
                best_action = action

        state, reward, terminated, truncated, info = env.step(best_action)
        total_reward += reward
        steps += 1
        if terminated or truncated:
            break

    return total_reward, env.get_wire_length(), steps


def random_episode(env: ComponentPlacementEnv, seed: int = None):
    """
    Run one episode selecting uniformly at random from valid actions.

    Parameters
    ----------
    env : ComponentPlacementEnv
    seed : int, optional

    Returns
    -------
    total_reward : float
    wire_length : float
    episode_length : int
    """
    state, info = env.reset(seed=seed)
    total_reward = 0.0
    steps = 0
    rng = np.random.default_rng(seed)

    while True:
        valid_actions = env.get_valid_actions()
        action = valid_actions[int(rng.integers(len(valid_actions)))]
        state, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        if terminated or truncated:
            break

    return total_reward, env.get_wire_length(), steps


# ======================================================================
# Main
# ======================================================================


def evaluate(args):
    """Load a checkpoint and run comparative evaluation."""
    env = ComponentPlacementEnv(
        grid_size=args.grid_size,
        num_components=args.num_components,
    )

    obs_dim = env.obs_dim
    action_dim = args.grid_size * args.grid_size

    agent = DQNAgent(
        obs_dim=obs_dim,
        action_dim=action_dim,
        device=args.device,
    )
    agent.load(args.model_path)
    print(f"Loaded checkpoint: {args.model_path}")
    print(f"Grid: {args.grid_size}x{args.grid_size}, Components: {args.num_components}")
    print(f"Evaluating over {args.episodes} episodes...\n")

    # Shared seeds for fair comparison
    eval_rng = np.random.default_rng(args.seed if args.seed else 12345)
    eval_seeds = [int(eval_rng.integers(0, 2**31)) for _ in range(args.episodes)]

    results = {}
    for name, fn in [
        ("DQN Agent", lambda s: rl_episode(env, agent, seed=s)),
        ("Greedy Baseline", lambda s: greedy_episode(env, seed=s)),
        ("Random Baseline", lambda s: random_episode(env, seed=s)),
    ]:
        rewards, wls, lens = [], [], []
        for s in tqdm(eval_seeds, desc=f"  {name}"):
            r, wl, l = fn(s)
            rewards.append(r)
            wls.append(wl)
            lens.append(l)
        results[name] = (rewards, wls, lens)

    # Formatted results table
    print(f"\n{'Method':<20} {'Mean Reward':>12} {'Std Reward':>12} "
          f"{'Mean WL':>10} {'Std WL':>10} {'Mean Len':>10}")
    print("-" * 76)
    for name, (rewards, wls, lens) in results.items():
        print(
            f"{name:<20} {np.mean(rewards):>12.2f} {np.std(rewards):>12.2f} "
            f"{np.mean(wls):>10.2f} {np.std(wls):>10.2f} "
            f"{np.mean(lens):>10.1f}"
        )

    # Example placement render
    print(f"\n{'='*60}")
    print("  Example RL Agent Placement")
    print(f"{'='*60}")
    env.reset(seed=eval_seeds[0])
    state, info = env.reset(seed=eval_seeds[0])
    done = False
    while not done:
        valid_actions = env.get_valid_actions()
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(agent.device)
            q_values = agent.policy_net(state_t).squeeze(0)
            mask = torch.full(
                (agent.action_dim,), float("-inf"), device=agent.device
            )
            for a in valid_actions:
                mask[a] = 0.0
            action = int((q_values + mask).argmax().item())
        state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    env.render()
    print(f"  Total wire length: {env.get_wire_length():.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate a trained DQN component placement agent."
    )
    parser.add_argument("--model_path", type=str, default="results/best_model.pt",
                        help="Path to the saved model checkpoint.")
    parser.add_argument("--episodes", type=int, default=200,
                        help="Number of evaluation episodes.")
    parser.add_argument("--grid_size", type=int, default=8,
                        help="Grid side length (must match training).")
    parser.add_argument("--num_components", type=int, default=6,
                        help="Number of components (must match training).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for evaluation.")
    parser.add_argument("--device", type=str, default="cpu",
                        help="PyTorch device.")
    args = parser.parse_args()

    evaluate(args)
