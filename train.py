"""Training script for the DQN component placement agent.

Trains a DQN with action masking on the ComponentPlacementEnv. Logs training
metrics to CSV, saves the best checkpoint by rolling average reward, and
runs a post-training evaluation comparing the learned policy against greedy
nearest-neighbor and random baselines.

Usage:
    python train.py --grid_size 8 --num_components 6 --steps 150000 --seed 42
"""

import argparse
import os
import sys
import time
import csv
from collections import deque

import numpy as np
import torch
from tqdm import tqdm

from environment.placement_env import ComponentPlacementEnv
from agent.dqn_agent import DQNAgent
from agent.replay_buffer import ReplayBuffer


# ======================================================================
# Baseline and evaluation helpers
# ======================================================================


def greedy_episode(env: ComponentPlacementEnv, seed: int = None):
    """
    Run one episode using a greedy nearest-neighbor heuristic.

    At each step, the heuristic places the current component at the
    unoccupied cell that minimizes the incremental wire length — the sum
    of Manhattan distances to all already-placed neighbors in the
    connectivity graph. This is a myopic policy: it only considers edges
    to previously placed components and cannot plan ahead.

    Parameters
    ----------
    env : ComponentPlacementEnv
        The placement environment instance.
    seed : int, optional
        Seed passed to env.reset() for reproducibility.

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

        # Evaluate each candidate placement by its incremental wire cost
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
    Run one episode using a uniform random policy over valid actions.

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


def rl_episode(env: ComponentPlacementEnv, agent: DQNAgent, seed: int = None):
    """
    Run one evaluation episode using pure exploitation (ε = 0).

    Computes Q-values directly from the policy network with action masking
    and takes the argmax — does not modify the agent's step count or
    exploration schedule.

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

        # Pure exploitation: Q-value argmax with action masking, no ε-greedy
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


# ======================================================================
# Main training loop
# ======================================================================


def train(args):
    """Execute the full training pipeline: train → evaluate → report."""
    os.makedirs("results", exist_ok=True)

    # ------------------------------------------------------------------
    # Reproducibility
    # ------------------------------------------------------------------
    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    # ------------------------------------------------------------------
    # Environment initialization
    # ------------------------------------------------------------------
    env = ComponentPlacementEnv(
        grid_size=args.grid_size,
        num_components=args.num_components,
        seed=args.seed,
    )

    # Assertion: verify observation dimension matches expectation
    obs_dim = env.obs_dim
    expected_dim = (
        args.grid_size ** 2 * 2
        + args.num_components
        + args.num_components ** 2
        + 1
    )
    assert obs_dim == expected_dim, (
        f"Environment obs_dim ({obs_dim}) != expected ({expected_dim}) "
        f"for grid_size={args.grid_size}, num_components={args.num_components}."
    )
    action_dim = args.grid_size * args.grid_size

    # ------------------------------------------------------------------
    # Agent and replay buffer
    # ------------------------------------------------------------------
    agent = DQNAgent(
        obs_dim=obs_dim,
        action_dim=action_dim,
        device=args.device,
    )
    buffer = ReplayBuffer(capacity=50000, device=torch.device(args.device))

    # Smoke test: verify a forward pass through the network
    test_obs, _ = env.reset()
    assert test_obs.shape == (obs_dim,), (
        f"Reset observation shape {test_obs.shape} != expected ({obs_dim},)"
    )
    with torch.no_grad():
        test_q = agent.policy_net(
            torch.FloatTensor(test_obs).unsqueeze(0).to(agent.device)
        )
        assert test_q.shape == (1, action_dim), (
            f"Q-network output shape {test_q.shape} != expected (1, {action_dim})"
        )

    print(f"{'='*60}")
    print(f"  RL Component Placement — Training")
    print(f"{'='*60}")
    print(f"  Grid size     : {args.grid_size}x{args.grid_size}")
    print(f"  Components    : {args.num_components}")
    print(f"  Obs dim       : {obs_dim}")
    print(f"  Action dim    : {action_dim}")
    print(f"  Device        : {args.device}")
    print(f"  Total steps   : {args.steps:,}")
    print(f"  Warmup steps  : 2,000")
    print(f"  Eval episodes : {args.eval_episodes}")
    print(f"{'='*60}\n")

    # ------------------------------------------------------------------
    # Training state
    # ------------------------------------------------------------------
    state, info = env.reset()
    episode_reward = 0.0
    episode_length = 0
    episode_count = 0
    best_avg_reward = float("-inf")
    warmup_steps = 2000

    # Rolling metric trackers
    recent_rewards = deque(maxlen=10)
    recent_wire_lengths = deque(maxlen=10)
    recent_losses = deque(maxlen=500)

    # CSV log
    csv_path = os.path.join("results", "training_log.csv")
    csv_file = open(csv_path, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        "step", "episode", "episode_reward", "wire_length",
        "avg_wire_length", "epsilon", "loss",
    ])

    log_interval = 500
    last_log_time = time.time()
    last_log_step = 0

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    pbar = tqdm(range(1, args.steps + 1), desc="Training", unit="step")

    for step in pbar:
        valid_actions = env.get_valid_actions()

        if step <= warmup_steps:
            # Warm-up phase: fill replay buffer with random transitions
            action = int(np.random.choice(valid_actions))
        else:
            action = agent.select_action(state, valid_actions)

        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        buffer.push(state, action, reward, next_state, done)
        episode_reward += reward
        episode_length += 1
        state = next_state

        # SGD update from replay buffer (after warmup, when buffer is large enough)
        if step > warmup_steps and len(buffer) >= agent.batch_size:
            batch = buffer.sample(agent.batch_size)
            loss = agent.learn(*batch)
            recent_losses.append(loss)

        # ----------------------------------------------------------
        # Episode boundary
        # ----------------------------------------------------------
        if done:
            episode_count += 1
            wire_length = env.get_wire_length()
            recent_rewards.append(episode_reward)
            recent_wire_lengths.append(wire_length)

            avg_wl = float(np.mean(recent_wire_lengths))
            avg_loss = float(np.mean(recent_losses)) if recent_losses else 0.0

            # Write one CSV row per completed episode
            csv_writer.writerow([
                step, episode_count,
                f"{episode_reward:.2f}", f"{wire_length:.2f}",
                f"{avg_wl:.2f}", f"{agent.epsilon:.4f}",
                f"{avg_loss:.6f}",
            ])
            csv_file.flush()

            # Save best model by rolling 10-episode average reward
            if len(recent_rewards) >= 10:
                avg_reward = float(np.mean(recent_rewards))
                if avg_reward > best_avg_reward:
                    best_avg_reward = avg_reward
                    agent.save(os.path.join("results", "best_model.pt"))

            # Reset for next episode
            state, info = env.reset()
            episode_reward = 0.0
            episode_length = 0

        # ----------------------------------------------------------
        # Console logging every log_interval steps
        # ----------------------------------------------------------
        if step % log_interval == 0:
            now = time.time()
            elapsed = max(now - last_log_time, 1e-6)
            steps_per_sec = (step - last_log_step) / elapsed
            last_log_time = now
            last_log_step = step

            avg_r = float(np.mean(recent_rewards)) if recent_rewards else 0.0
            avg_wl = float(np.mean(recent_wire_lengths)) if recent_wire_lengths else 0.0
            avg_l = float(np.mean(recent_losses)) if recent_losses else 0.0

            pbar.set_postfix({
                "ep": episode_count,
                "avg_r": f"{avg_r:.1f}",
                "avg_wl": f"{avg_wl:.1f}",
                "eps": f"{agent.epsilon:.3f}",
                "loss": f"{avg_l:.4f}",
                "sps": f"{steps_per_sec:.0f}",
            })

    csv_file.close()

    # Save final model unconditionally
    final_path = os.path.join("results", "final_model.pt")
    agent.save(final_path)
    print(f"\nTraining complete. {episode_count} episodes over {args.steps:,} steps.")
    print(f"Best rolling avg reward (last 10 eps): {best_avg_reward:.2f}")
    print(f"Training log: {csv_path}")
    print(f"Final model:  {final_path}")

    # ==================================================================
    # Post-training evaluation
    # ==================================================================
    print(f"\n{'='*60}")
    print(f"  Post-Training Evaluation ({args.eval_episodes} episodes)")
    print(f"{'='*60}")

    # Load best checkpoint if it exists
    best_path = os.path.join("results", "best_model.pt")
    if os.path.exists(best_path):
        agent.load(best_path)
        print("  Loaded best model checkpoint.\n")
    else:
        print("  No best checkpoint found; using final model.\n")

    eval_env = ComponentPlacementEnv(
        grid_size=args.grid_size,
        num_components=args.num_components,
    )

    # Shared seeds across all three methods for fair comparison
    eval_rng = np.random.default_rng(args.seed if args.seed else 12345)
    eval_seeds = [int(eval_rng.integers(0, 2**31)) for _ in range(args.eval_episodes)]

    rl_rewards, rl_wls = [], []
    greedy_rewards, greedy_wls = [], []
    random_rewards, random_wls = [], []

    for s in tqdm(eval_seeds, desc="  RL agent"):
        r, wl, _ = rl_episode(eval_env, agent, seed=s)
        rl_rewards.append(r)
        rl_wls.append(wl)

    for s in tqdm(eval_seeds, desc="  Greedy baseline"):
        r, wl, _ = greedy_episode(eval_env, seed=s)
        greedy_rewards.append(r)
        greedy_wls.append(wl)

    for s in tqdm(eval_seeds, desc="  Random baseline"):
        r, wl, _ = random_episode(eval_env, seed=s)
        random_rewards.append(r)
        random_wls.append(wl)

    # ------------------------------------------------------------------
    # Formatted results table
    # ------------------------------------------------------------------
    print(f"\n{'Method':<20} {'Mean Reward':>12} {'Std Reward':>12} "
          f"{'Mean WL':>10} {'Std WL':>10}")
    print("-" * 66)
    for name, rewards, wls in [
        ("DQN Agent", rl_rewards, rl_wls),
        ("Greedy Baseline", greedy_rewards, greedy_wls),
        ("Random Baseline", random_rewards, random_wls),
    ]:
        print(
            f"{name:<20} {np.mean(rewards):>12.2f} {np.std(rewards):>12.2f} "
            f"{np.mean(wls):>10.2f} {np.std(wls):>10.2f}"
        )

    # Save evaluation results for visualize.py
    eval_csv_path = os.path.join("results", "eval_results.csv")
    with open(eval_csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "reward", "wire_length"])
        for r, wl in zip(rl_rewards, rl_wls):
            w.writerow(["DQN Agent", f"{r:.2f}", f"{wl:.2f}"])
        for r, wl in zip(greedy_rewards, greedy_wls):
            w.writerow(["Greedy Baseline", f"{r:.2f}", f"{wl:.2f}"])
        for r, wl in zip(random_rewards, random_wls):
            w.writerow(["Random Baseline", f"{r:.2f}", f"{wl:.2f}"])
    print(f"\nEvaluation results: {eval_csv_path}")
    print(f"\nDone. Run `python visualize.py` to generate figures.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train a DQN agent for graph-based component placement optimization."
    )
    parser.add_argument("--grid_size", type=int, default=8,
                        help="Side length of the square placement grid.")
    parser.add_argument("--num_components", type=int, default=6,
                        help="Number of components to place.")
    parser.add_argument("--steps", type=int, default=150000,
                        help="Total environment steps to train for.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility.")
    parser.add_argument("--device", type=str, default="cpu",
                        help="PyTorch device ('cpu' or 'cuda').")
    parser.add_argument("--eval_episodes", type=int, default=200,
                        help="Number of episodes for post-training evaluation.")
    args = parser.parse_args()

    train(args)
