"""Visualization script for training results and placement quality.

Generates three publication-quality figures from training artifacts:

1. results/learning_curve.png
   Episode reward (50-episode rolling average + raw) and average wire length.

2. results/wire_length_comparison.png
   Grouped bar chart comparing RL agent, greedy baseline, and random baseline.

3. results/placement_example.png
   Side-by-side placement visualization (RL vs random) on the same instance,
   with components drawn as labeled circles and wires color-coded by length.

Usage:
    python visualize.py [--model_path results/best_model.pt]
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving figures
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from environment.placement_env import ComponentPlacementEnv
from agent.dqn_agent import DQNAgent


# ======================================================================
# Figure 1: Learning Curve
# ======================================================================


def plot_learning_curve(csv_path: str, save_path: str) -> None:
    """
    Plot training episode reward and wire length over time.

    Left y-axis: episode reward (raw as faded dots, 50-episode rolling
    average as a solid line). Right y-axis: average wire length.

    Parameters
    ----------
    csv_path : str
        Path to training_log.csv produced by train.py.
    save_path : str
        Output path for the figure (e.g., results/learning_curve.png).
    """
    df = pd.read_csv(csv_path)

    fig, ax1 = plt.subplots(figsize=(12, 5))

    episodes = df["episode"].values
    rewards = df["episode_reward"].astype(float).values

    # Raw episode reward (faded)
    ax1.scatter(episodes, rewards, alpha=0.08, s=6, color="steelblue", label="Raw reward")

    # 50-episode rolling average reward
    window = min(50, len(rewards))
    if window > 0:
        rolling_avg = pd.Series(rewards).rolling(window=window, min_periods=1).mean()
        ax1.plot(episodes, rolling_avg, color="steelblue", linewidth=2,
                 label=f"Reward ({window}-ep avg)")

    ax1.set_xlabel("Episode", fontsize=12)
    ax1.set_ylabel("Episode Reward", fontsize=12, color="steelblue")
    ax1.tick_params(axis="y", labelcolor="steelblue")
    ax1.grid(True, alpha=0.3)

    # Right y-axis: wire length
    ax2 = ax1.twinx()
    if "wire_length" in df.columns:
        wire_lengths = df["wire_length"].astype(float).values
    elif "avg_wire_length" in df.columns:
        wire_lengths = df["avg_wire_length"].astype(float).values
    else:
        wire_lengths = np.zeros(len(episodes))

    rolling_wl = pd.Series(wire_lengths).rolling(window=window, min_periods=1).mean()
    ax2.plot(episodes, rolling_wl, color="tomato", linewidth=2, linestyle="--",
             label=f"Wire length ({window}-ep avg)")
    ax2.set_ylabel("Wire Length", fontsize=12, color="tomato")
    ax2.tick_params(axis="y", labelcolor="tomato")

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=10)

    ax1.set_title("Training Progress: Episode Reward and Wire Length", fontsize=14,
                  fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ======================================================================
# Figure 2: Wire Length Comparison Bar Chart
# ======================================================================


def plot_wire_length_comparison(eval_csv_path: str, save_path: str) -> None:
    """
    Grouped bar chart comparing mean wire length (with std error bars)
    for the RL agent, greedy baseline, and random baseline.

    Parameters
    ----------
    eval_csv_path : str
        Path to eval_results.csv produced by train.py.
    save_path : str
        Output path for the figure.
    """
    df = pd.read_csv(eval_csv_path)

    methods = ["DQN Agent", "Greedy Baseline", "Random Baseline"]
    colors = ["#2196F3", "#4CAF50", "#FF9800"]
    means, stds = [], []

    for method in methods:
        subset = df[df["method"] == method]["wire_length"].astype(float)
        means.append(subset.mean())
        stds.append(subset.std())

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(methods))

    bars = ax.bar(x, means, yerr=stds, width=0.5, color=colors, edgecolor="black",
                  linewidth=0.8, capsize=8, error_kw={"linewidth": 1.5})

    # Value labels on bars
    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + std + 0.5,
                f"{mean:.1f}", ha="center", va="bottom", fontweight="bold", fontsize=11)

    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=11)
    ax.set_ylabel("Total Wire Length (Manhattan)", fontsize=12)
    ax.set_title("Wire Length Comparison: RL Agent vs Baselines", fontsize=14,
                 fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ======================================================================
# Figure 3: Placement Example (RL vs Random, side by side)
# ======================================================================


def run_rl_episode(env: ComponentPlacementEnv, agent: DQNAgent, seed: int):
    """Run one RL episode with pure exploitation for visualization."""
    state, info = env.reset(seed=seed)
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
        if terminated or truncated:
            break
    return env.get_wire_length(), dict(env.component_positions), list(env.edges)


def run_random_episode(env: ComponentPlacementEnv, seed: int):
    """Run one random-policy episode for visualization."""
    state, info = env.reset(seed=seed)
    rng = np.random.default_rng(seed + 99999)  # Offset to get different actions
    while True:
        valid_actions = env.get_valid_actions()
        action = valid_actions[int(rng.integers(len(valid_actions)))]
        state, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    return env.get_wire_length(), dict(env.component_positions), list(env.edges)


def draw_placement(ax, grid_size: int, positions: dict, edges: list,
                   title: str) -> None:
    """
    Draw a single placement on the given matplotlib axes.

    Components are labeled circles; wires are lines color-coded from
    green (short) to red (long) by Manhattan distance.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    grid_size : int
    positions : dict
        {component_index: (row, col)}.
    edges : list of (int, int)
    title : str
        Panel title including total wire length.
    """
    N = grid_size

    # Grid background
    for i in range(N + 1):
        ax.axhline(y=i - 0.5, color="gray", linewidth=0.5, alpha=0.3)
        ax.axvline(x=i - 0.5, color="gray", linewidth=0.5, alpha=0.3)

    # Cell shading for occupied positions
    for comp_idx, (r, c) in positions.items():
        rect = plt.Rectangle((c - 0.5, r - 0.5), 1, 1,
                              facecolor="#E3F2FD", edgecolor="none", zorder=0)
        ax.add_patch(rect)

    # Compute wire lengths for color normalization
    wire_lengths = []
    for (i, j) in edges:
        if i in positions and j in positions:
            ri, ci = positions[i]
            rj, cj = positions[j]
            wl = abs(ri - rj) + abs(ci - cj)
            wire_lengths.append(wl)

    max_wl = max(wire_lengths) if wire_lengths else 1
    min_wl = min(wire_lengths) if wire_lengths else 0
    wl_range = max(max_wl - min_wl, 1)

    # Draw wires: green (short) → red (long)
    cmap = plt.cm.RdYlGn_r
    for (i, j) in edges:
        if i in positions and j in positions:
            ri, ci = positions[i]
            rj, cj = positions[j]
            wl = abs(ri - rj) + abs(ci - cj)
            norm = (wl - min_wl) / wl_range
            color = cmap(norm)
            ax.plot([ci, cj], [ri, rj], color=color, linewidth=2.5,
                    alpha=0.7, zorder=1, solid_capstyle="round")

    # Draw components as labeled circles
    for comp_idx, (r, c) in positions.items():
        circle = plt.Circle((c, r), 0.32, facecolor="#1565C0", edgecolor="white",
                             linewidth=2, zorder=3)
        ax.add_patch(circle)
        ax.text(c, r, str(comp_idx), ha="center", va="center",
                fontweight="bold", color="white", fontsize=11, zorder=4)

    ax.set_xlim(-0.7, N - 0.3)
    ax.set_ylim(N - 0.3, -0.7)  # Invert so row 0 is at top
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Column", fontsize=10)
    ax.set_ylabel("Row", fontsize=10)
    ax.set_xticks(range(N))
    ax.set_yticks(range(N))


def plot_placement_example(
    env: ComponentPlacementEnv,
    agent: DQNAgent,
    seed: int,
    save_path: str,
) -> None:
    """
    Side-by-side placement: RL agent (left) vs random baseline (right)
    on the same problem instance.

    Parameters
    ----------
    env : ComponentPlacementEnv
    agent : DQNAgent
    seed : int
        Shared seed so both methods see the same connectivity graph.
    save_path : str
    """
    rl_wl, rl_pos, edges = run_rl_episode(env, agent, seed)
    rand_wl, rand_pos, _ = run_random_episode(env, seed)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    draw_placement(ax1, env.grid_size, rl_pos, edges,
                   f"DQN Agent — Wire Length: {rl_wl:.0f}")
    draw_placement(ax2, env.grid_size, rand_pos, edges,
                   f"Random Baseline — Wire Length: {rand_wl:.0f}")

    # Color bar legend
    sm = plt.cm.ScalarMappable(cmap=plt.cm.RdYlGn_r,
                                norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=[ax1, ax2], shrink=0.6, pad=0.04)
    cbar.set_label("Relative Wire Length (green=short, red=long)", fontsize=10)

    fig.suptitle("Component Placement: Learned Policy vs Random Baseline",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ======================================================================
# Main
# ======================================================================


def main(args):
    """Generate all three visualization figures."""
    os.makedirs("results", exist_ok=True)

    print(f"{'='*50}")
    print(f"  Generating Visualization Figures")
    print(f"{'='*50}\n")

    # Figure 1: Learning curve
    csv_path = os.path.join("results", "training_log.csv")
    if os.path.exists(csv_path):
        plot_learning_curve(csv_path, os.path.join("results", "learning_curve.png"))
    else:
        print(f"  [SKIP] {csv_path} not found. Run train.py first.")

    # Figure 2: Wire length comparison
    eval_csv = os.path.join("results", "eval_results.csv")
    if os.path.exists(eval_csv):
        plot_wire_length_comparison(eval_csv,
                                    os.path.join("results", "wire_length_comparison.png"))
    else:
        print(f"  [SKIP] {eval_csv} not found. Run train.py first.")

    # Figure 3: Placement example (requires model checkpoint)
    model_path = args.model_path
    if os.path.exists(model_path):
        env = ComponentPlacementEnv(
            grid_size=args.grid_size,
            num_components=args.num_components,
        )
        agent = DQNAgent(
            obs_dim=env.obs_dim,
            action_dim=args.grid_size * args.grid_size,
            device=args.device,
        )
        agent.load(model_path)
        plot_placement_example(
            env, agent, seed=args.seed,
            save_path=os.path.join("results", "placement_example.png"),
        )
    else:
        print(f"  [SKIP] {model_path} not found. Run train.py first.")

    print(f"\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate visualization figures from training results."
    )
    parser.add_argument("--model_path", type=str, default="results/best_model.pt",
                        help="Path to the saved model checkpoint.")
    parser.add_argument("--grid_size", type=int, default=8,
                        help="Grid side length (must match training).")
    parser.add_argument("--num_components", type=int, default=6,
                        help="Number of components (must match training).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed for the example placement episode.")
    parser.add_argument("--device", type=str, default="cpu",
                        help="PyTorch device.")
    args = parser.parse_args()

    main(args)
