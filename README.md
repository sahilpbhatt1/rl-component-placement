# RL for Graph-Based Component Placement Optimization

## Overview

Component placement is a foundational and computationally hard problem in electronic design automation (EDA). Given a netlist — a graph where nodes represent electronic components and edges represent required wire connections — the placement problem asks: in what spatial arrangement should components be positioned to minimize total wire length, routing congestion, and thermal stress while satisfying area and connectivity constraints? These tradeoffs map directly to the power-delay-area (PDA) objectives central to both digital and analog circuit design.

Classical EDA approaches to placement include simulated annealing (used in tools like Capo and RePlAce), force-directed methods, and integer programming formulations. While effective, these methods require significant domain-specific tuning and do not generalize across netlists without complete re-optimization. Recent work has demonstrated that reinforcement learning can learn placement policies that generalize across problem instances, most notably in Google's chip floorplanning work (Mirhoseini et al., 2021) using policy gradient methods trained on graph neural network encodings of the netlist, and in subsequent work applying GNNs to represent netlist structure for transferable placement.

This project frames component placement as a **sequential Markov decision process (MDP)** and trains a **Deep Q-Network (DQN)** agent to learn a placement policy that minimizes estimated wire length and routing congestion. The environment is implemented as a custom [Gymnasium](https://gymnasium.farama.org/) environment with **action masking** to enforce hard placement constraints. The reward function is **multi-objective**, combining an incremental wire length penalty with a congestion term that reflects the spatial density and thermal management considerations present in real hardware design.

This work is motivated by [AsterQuanta](https://asterquanta.com/)'s research agenda on RL-driven semiconductor design, particularly their focus on graph node and edge placement optimization for analog and digital circuit layouts.

---

## Problem Formulation as an MDP

**State** $s_t$: The state at timestep $t$ encodes: (1) the current grid occupancy as a binary matrix, (2) the positions of previously placed components as a normalized identity map, (3) a one-hot encoding of the component currently being placed, (4) the full connectivity graph as a flattened adjacency matrix (the netlist), and (5) a scalar placement progress indicator. This gives the agent complete information about the graph structure and the current partial solution — a fully observable MDP.

**Action** $a_t$: Select a grid cell $(r, c)$ on an $N \times N$ grid to place the current component. Invalid actions (occupied cells) are masked from the policy using a standard constrained RL technique: Q-values for invalid actions are set to $-\infty$ before the argmax, ensuring infeasible placements are never selected during exploitation and never sampled during exploration.

**Reward** $r_t$: Multi-objective, combining three terms:
- $-\lambda_w \cdot \Delta L_t$: negative incremental wire length at step $t$, where wire length is the Manhattan distance between connected component pairs. Encourages minimizing routing cost at each placement step.
- $-\lambda_c \cdot C_t$: congestion penalty based on the density of placed components within Manhattan distance 2 of the new placement, normalized by the total component count. Encourages spatial spread — directly relevant to thermal management in real layouts where heat dissipation requires physical separation.
- Terminal bonus/penalty: a reward of $+50$ if total wire length is below 50% of the worst-case maximum, $+25$ if below 65%, or $-10$ otherwise. This provides a sparse long-horizon signal that shapes the final solution quality.

**Episode**: Sequential placement of all $K$ components onto the grid. Terminates when every component has been assigned a position.

---

## Architecture and Implementation

**Q-Network**: A feedforward network with architecture:

$$\text{input} \rightarrow 512 \xrightarrow{\text{LayerNorm, ReLU}} 512 \xrightarrow{\text{LayerNorm, ReLU}} 256 \xrightarrow{\text{ReLU}} \text{output}$$

LayerNorm is applied after the first two hidden layers to stabilize training on an observation vector that concatenates heterogeneous features — binary occupancy, normalized indices, one-hot encodings, and adjacency values — across different numerical scales. Without normalization, these varying magnitudes can destabilize early training. This is a deliberate architectural choice for composite observation spaces.

**Action Masking**: During exploitation, Q-values for occupied cells are set to $-\infty$ before argmax, guaranteeing the selected action is always feasible. During exploration ($\varepsilon$-greedy), actions are sampled uniformly from the set of valid (unoccupied) cells only. This ensures the agent never wastes capacity learning to avoid obviously infeasible actions — a standard technique in constrained RL (Huang et al., 2020) and directly applicable to EDA problems where design rule constraints (DRC) forbid certain placements.

**Exploration**: Linear $\varepsilon$-greedy decay from 1.0 to 0.05 over 60,000 agent steps, constrained to valid actions throughout.

**Replay Buffer**: Circular buffer with capacity 50,000. Training begins after 2,000 warm-up transitions collected under a uniform random policy.

**Optimization**: Adam optimizer, learning rate $3 \times 10^{-4}$, minibatch size 128, discount factor $\gamma = 0.99$, Huber (smooth L1) loss for robustness to reward outliers. Target network hard update every 1,000 steps. Gradient clipping at norm 10.

---

## Results

| Method | Mean Wire Length | Std | Mean Episode Reward |
|---|---|---|---|
| DQN Agent | — | — | — |
| Greedy Baseline | — | — | — |
| Random Baseline | — | — | — |

*Run `python train.py` to populate. Results are averages over 200 evaluation episodes with shared random seeds across all three methods for fair comparison.*

### Learning Curve

![Learning Curve](results/learning_curve.png)

### Wire Length Comparison

![Wire Length Comparison](results/wire_length_comparison.png)

### Placement Example

![Placement Example](results/placement_example.png)

---

## Installation

```bash
git clone https://github.com/sahilpbhatt1/rl-component-placement.git
cd rl-component-placement
pip install -r requirements.txt
```

---

## Usage

```bash
# Train the DQN agent (default: 150k steps, 8×8 grid, 6 components)
python train.py --grid_size 8 --num_components 6 --steps 150000 --seed 42

# Evaluate a saved checkpoint against baselines
python evaluate.py --model_path results/best_model.pt --episodes 200

# Generate visualization figures from training artifacts
python visualize.py
```

On a machine with CUDA support:
```bash
python train.py --device cuda --steps 150000
```

---

## Project Structure

```
rl-component-placement/
├── README.md                          # This document
├── requirements.txt                   # Python dependencies
├── environment/
│   ├── __init__.py
│   └── placement_env.py              # Custom Gymnasium MDP: state encoding,
│                                     #   action masking, multi-objective reward,
│                                     #   random netlist generation
├── agent/
│   ├── __init__.py
│   ├── dqn_agent.py                  # DQN with LayerNorm Q-network, masked
│   │                                 #   ε-greedy, hard target network updates
│   └── replay_buffer.py             # Circular experience replay buffer
├── train.py                          # Full training loop: warmup, logging,
│                                     #   checkpointing, baseline evaluation
├── evaluate.py                       # Standalone evaluation & comparison script
├── visualize.py                      # Learning curves, bar charts, placement plots
├── notebooks/
│   └── results_analysis.ipynb        # Interactive analysis notebook
└── results/                          # Checkpoints, training logs, figures
    └── .gitkeep
```

---

## Connection to RL for Semiconductor Design

The MDP formulation in this project is a deliberate structural abstraction of the placement problems addressed in production EDA tools and in the emerging RL-for-hardware literature. Several design choices directly reflect the real problem:

**Graph-structured state**: The connectivity matrix in the observation encodes the netlist graph — the same graph structure that defines wire routing requirements in real chip design. Extending this to a graph neural network (GNN) encoder, as in Mirhoseini et al. (2021) and subsequent work, would allow the agent to generalize across netlists of varying topology without retraining. The current flat adjacency encoding serves as a proof of concept for graph-aware RL placement.

**Multi-objective reward**: The combination of wire length and congestion penalties mirrors the power-delay-area tradeoff central to analog and digital design. In production settings, these objectives extend to include parasitic capacitance, signal integrity, IR drop, and thermal gradients. The reward weighting structure ($\lambda_w$, $\lambda_c$) is designed to be modular: additional objectives can be added as weighted penalty terms without restructuring the MDP.

**Action masking**: Enforcing hard placement constraints via action masking is directly applicable to real layout problems where design rule constraints (DRC) — minimum spacing, keepout zones, pin accessibility — forbid certain placements regardless of their objective value. The masking implementation here (Q-values → $-\infty$ for invalid actions) is the standard approach in constrained discrete-action RL.

**Sequential decision-making**: The sequential MDP formulation scales naturally to hierarchical and multi-agent extensions. For example, a high-level agent could perform floorplanning (block-level assignment) while a lower-level agent handles detailed placement within each block — the nested RL structure described in AsterQuanta's research focus and relevant to complex system-on-chip designs.

**Primary gap to production**: Manhattan distance is a coarse proxy for parasitic wire resistance and capacitance, and the grid abstraction ignores continuous device sizing, process variation (corners), and multi-layer routing. Replacing the distance-based reward with outputs from a SPICE-compatible simulator (e.g., ngspice or Xyce), and expanding the action space to include device parameter tuning, would constitute the full RL-for-analog-design problem. The MDP structure, training pipeline, and action masking developed here transfer directly to that setting.

---

## References

- Mirhoseini, A., Goldie, A., Yazgan, M., et al. (2021). A graph placement methodology for fast chip design. *Nature*, 594, 207–212.
- Cheng, R., Yan, J., et al. (2019). RePlAce: Advancing Solution Quality and Routability Validation in Global Placement. *IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems*.
- Huang, S., Ontañón, S. (2020). A Closer Look at Invalid Action Masking in Policy Gradient Algorithms. *arXiv:2006.14171*.
- Sutton, R.S., Barto, A.G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
- Vinyals, O., Fortunato, M., Jaitly, N. (2015). Pointer Networks. *NeurIPS*.
- Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533.

---

## Author

**Sahil Bhatt**
MASc, Mechanical & Industrial Engineering — Toronto Metropolitan University
[LinkedIn](https://linkedin.com/in/sahilpbhatt) | [Google Scholar](https://scholar.google.com/citations?user=JDm0Q7sAAAAJ&hl=en&oi=sra) | [GitHub](https://github.com/sahilpbhatt1) | sahil.bhatt@torontomu.ca
