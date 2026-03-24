"""Custom Gymnasium environment for sequential component placement on a grid.

Models the problem of placing K electronic components onto an N×N grid as a
Markov decision process (MDP). A connectivity graph (netlist) defines which
component pairs must be connected by wires. The agent places one component
per timestep. The reward function is multi-objective, combining incremental
wire length penalties with a congestion term to encourage spatially distributed
placements.

This formulation mirrors the graph node and edge placement optimization problem
central to electronic design automation (EDA) and analog circuit layout.
"""

import gymnasium
from gymnasium import spaces
import numpy as np
from typing import Optional, List, Tuple, Dict


class ComponentPlacementEnv(gymnasium.Env):
    """
    Gymnasium environment for sequential component placement on a 2D grid.

    The agent sequentially places K components on an N×N grid. At each step,
    it selects a grid cell for the current component. The reward combines
    incremental wire length (Manhattan distance over connectivity edges) with
    a local congestion penalty. Action masking prevents placement on occupied
    cells.

    Parameters
    ----------
    grid_size : int
        Side length of the square placement grid. Default: 8.
    num_components : int
        Number of components to place. Must be <= grid_size^2. Default: 6.
    connectivity : list of tuple of (int, int), optional
        Edge list [(i, j), ...] defining which component pairs require a wire
        connection (the netlist). If None, a random connected graph is generated
        at each reset using a random spanning tree plus additional edges to
        reach approximately 1.5× minimum connectivity.
    wire_length_weight : float
        Scalar weight λ_w on the incremental wire length penalty in the reward.
        Default: 1.0.
    congestion_weight : float
        Scalar weight λ_c on the local congestion penalty in the reward.
        Default: 0.3.
    seed : int, optional
        Random seed for reproducibility of graph generation and resets.

    Observation Space
    -----------------
    Flat float32 vector of dimension obs_dim:
        grid_size² (occupancy) + grid_size² (identity map) +
        num_components (one-hot) + num_components² (adjacency) + 1 (progress)

    Action Space
    ------------
    Discrete(grid_size²). Action a maps to row = a // grid_size, col = a % grid_size.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        grid_size: int = 8,
        num_components: int = 6,
        connectivity: Optional[List[Tuple[int, int]]] = None,
        wire_length_weight: float = 1.0,
        congestion_weight: float = 0.3,
        seed: Optional[int] = None,
    ):
        super().__init__()

        assert num_components <= grid_size * grid_size, (
            f"Cannot place {num_components} components on a "
            f"{grid_size}x{grid_size} grid ({grid_size**2} cells)."
        )

        self.grid_size = grid_size
        self.num_components = num_components
        self._connectivity_input = connectivity
        self.wire_length_weight = wire_length_weight
        self.congestion_weight = congestion_weight
        self._seed = seed

        # Observation dimension: occupancy + identity + one_hot + adjacency + progress
        self.obs_dim = (
            grid_size * grid_size           # Binary grid occupancy
            + grid_size * grid_size         # Normalized component identity map
            + num_components                # One-hot: which component is being placed
            + num_components * num_components  # Flattened adjacency matrix (netlist)
            + 1                             # Scalar placement progress
        )

        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(grid_size * grid_size)

        # Internal state — initialized properly in reset()
        self.grid: Optional[np.ndarray] = None
        self.component_map: Optional[np.ndarray] = None
        self.component_positions: Dict[int, Tuple[int, int]] = {}
        self.current_component: int = 0
        self.edges: List[Tuple[int, int]] = []
        self.adjacency_matrix: Optional[np.ndarray] = None
        self._rng = np.random.default_rng(seed)

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, dict]:
        """
        Reset the environment to an empty grid with a new or existing connectivity graph.

        Parameters
        ----------
        seed : int, optional
            If provided, recreates the internal RNG for full reproducibility.
        options : dict, optional
            Unused. Present for Gymnasium API compatibility.

        Returns
        -------
        observation : np.ndarray
            Initial observation vector of shape (obs_dim,).
        info : dict
            Contains 'connectivity' (edge list) and 'num_edges'.
        """
        super().reset(seed=seed)

        if seed is not None:
            self._rng = np.random.default_rng(seed)

        # Fresh empty grid
        self.grid = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        self.component_map = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        self.component_positions = {}
        self.current_component = 0

        # Generate or reuse connectivity graph (netlist)
        if self._connectivity_input is not None:
            self.edges = list(self._connectivity_input)
        else:
            self.edges = self._generate_random_connectivity()

        # Build symmetric binary adjacency matrix for the observation vector
        self.adjacency_matrix = np.zeros(
            (self.num_components, self.num_components), dtype=np.float32
        )
        for i, j in self.edges:
            self.adjacency_matrix[i, j] = 1.0
            self.adjacency_matrix[j, i] = 1.0

        obs = self._get_obs()
        info = {
            "connectivity": self.edges,
            "num_edges": len(self.edges),
        }
        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """
        Place the current component at the grid cell specified by action.

        If the cell is already occupied, a penalty of -5 is applied and the
        component is NOT placed (the agent must try again).

        Parameters
        ----------
        action : int
            Flattened grid index. Maps to row = action // grid_size,
            col = action % grid_size.

        Returns
        -------
        observation : np.ndarray
            Updated observation vector of shape (obs_dim,).
        reward : float
            Multi-objective scalar reward (see class docstring).
        terminated : bool
            True when all K components have been placed.
        truncated : bool
            Always False (no external step limit enforced by the env).
        info : dict
            Keys: 'wire_length', 'delta_wire_length', 'congestion_score',
            'invalid_action'.
        """
        row = action // self.grid_size
        col = action % self.grid_size

        info = {
            "invalid_action": False,
            "delta_wire_length": 0.0,
            "congestion_score": 0.0,
            "wire_length": 0.0,
        }

        # ------------------------------------------------------------------
        # Invalid action: cell is already occupied
        # Penalty of -5; component is NOT advanced (agent retries).
        # ------------------------------------------------------------------
        if self.grid[row, col] == 1:
            info["invalid_action"] = True
            info["wire_length"] = self.get_wire_length()
            obs = self._get_obs()
            return obs, -5.0, False, False, info

        # ------------------------------------------------------------------
        # Valid placement: update grid state
        # ------------------------------------------------------------------
        self.grid[row, col] = 1.0
        # Normalized component index in identity map (occupancy disambiguates
        # component 0 from empty cells since occupancy[r,c] == 1 for placed).
        self.component_map[row, col] = self.current_component / self.num_components
        self.component_positions[self.current_component] = (row, col)

        # ------------------------------------------------------------------
        # Delta wire length: sum of Manhattan distances to already-placed
        # neighbors in the connectivity graph. Only edges with BOTH endpoints
        # placed contribute. This is the incremental cost of this placement.
        # ------------------------------------------------------------------
        delta_wl = 0.0
        for (ei, ej) in self.edges:
            if ei == self.current_component and ej in self.component_positions:
                rj, cj = self.component_positions[ej]
                delta_wl += abs(row - rj) + abs(col - cj)
            elif ej == self.current_component and ei in self.component_positions:
                ri, ci = self.component_positions[ei]
                delta_wl += abs(row - ri) + abs(col - ci)

        # ------------------------------------------------------------------
        # Congestion penalty: count of previously placed components within
        # Manhattan distance <= 2 of the new placement, normalized by K.
        # Encourages spatial spread — relevant to thermal management in real
        # semiconductor layouts where heat dissipation requires physical
        # separation between active components.
        # ------------------------------------------------------------------
        congestion_count = 0
        for comp_idx, (rp, cp) in self.component_positions.items():
            if comp_idx != self.current_component:
                if abs(row - rp) + abs(col - cp) <= 2:
                    congestion_count += 1
        congestion_score = congestion_count / self.num_components

        # ------------------------------------------------------------------
        # Multi-objective reward: -λ_w · ΔL - λ_c · C
        # ------------------------------------------------------------------
        reward = (
            -self.wire_length_weight * delta_wl
            - self.congestion_weight * congestion_score
        )

        # Advance to the next component
        self.current_component += 1

        # Check if all components have been placed
        terminated = self.current_component >= self.num_components

        # ------------------------------------------------------------------
        # Terminal bonus/penalty: incentivize low total wire length relative
        # to the worst-case maximum. Thresholds at 50% and 65% of the
        # maximum possible wire length for the given graph and grid.
        # ------------------------------------------------------------------
        if terminated:
            total_wl = self.get_wire_length()
            max_wl = self._max_possible_wire_length()
            if max_wl > 0:
                ratio = total_wl / max_wl
                if ratio < 0.5:
                    reward += 50.0
                elif ratio < 0.65:
                    reward += 25.0
                else:
                    reward -= 10.0

        info["delta_wire_length"] = delta_wl
        info["congestion_score"] = congestion_score
        info["wire_length"] = self.get_wire_length()

        obs = self._get_obs()
        return obs, reward, terminated, False, info

    def _get_obs(self) -> np.ndarray:
        """
        Construct the flat observation vector.

        Layout (concatenated):
            [grid_occupancy | component_identity_map | one_hot_current |
             flattened_adjacency | placement_progress]

        Returns
        -------
        obs : np.ndarray
            Float32 vector of shape (self.obs_dim,).
        """
        # 1. Grid occupancy: binary N×N (1 where occupied, 0 elsewhere)
        occupancy = self.grid.flatten()

        # 2. Component identity map: N×N, each occupied cell holds
        #    component_index / num_components, empty cells are 0.0
        identity = self.component_map.flatten()

        # 3. One-hot encoding of the component currently being placed.
        #    All zeros if the episode is terminated (no component to place).
        one_hot = np.zeros(self.num_components, dtype=np.float32)
        if self.current_component < self.num_components:
            one_hot[self.current_component] = 1.0

        # 4. Flattened adjacency matrix (constant within an episode)
        adj_flat = self.adjacency_matrix.flatten()

        # 5. Scalar placement progress: fraction of components placed
        progress = np.array(
            [self.current_component / self.num_components], dtype=np.float32
        )

        obs = np.concatenate([occupancy, identity, one_hot, adj_flat, progress])
        assert obs.shape == (self.obs_dim,), (
            f"Observation shape mismatch: expected ({self.obs_dim},), got {obs.shape}"
        )
        return obs

    def get_wire_length(self) -> float:
        """
        Compute total Manhattan wire length over all connectivity edges
        where both endpoints have been placed.

        Returns
        -------
        total_wl : float
            Sum of Manhattan distances |r_i - r_j| + |c_i - c_j| for each
            edge (i, j) with both i and j placed on the grid.
        """
        total_wl = 0.0
        for (i, j) in self.edges:
            if i in self.component_positions and j in self.component_positions:
                ri, ci = self.component_positions[i]
                rj, cj = self.component_positions[j]
                total_wl += abs(ri - rj) + abs(ci - cj)
        return total_wl

    def get_valid_actions(self) -> List[int]:
        """
        Return the list of valid (unoccupied) action indices.

        Returns
        -------
        valid : list of int
            Flattened grid indices where no component has been placed.
        """
        valid = []
        for idx in range(self.grid_size * self.grid_size):
            row = idx // self.grid_size
            col = idx % self.grid_size
            if self.grid[row, col] == 0:
                valid.append(idx)
        return valid

    def get_connectivity_graph(self) -> Dict[int, List[int]]:
        """
        Return the connectivity graph as an adjacency list.

        Returns
        -------
        adj_list : dict
            Maps each component index to a list of its connected neighbors.
        """
        adj_list: Dict[int, List[int]] = {
            i: [] for i in range(self.num_components)
        }
        for (i, j) in self.edges:
            adj_list[i].append(j)
            adj_list[j].append(i)
        return adj_list

    def render(self, mode: str = "human") -> None:
        """
        Print a text representation of the current grid to stdout.

        Cells occupied by a component display the 0-indexed component ID.
        Empty cells display '.'.
        """
        # Reverse map: (row, col) -> component index
        pos_to_comp = {}
        for comp_idx, (r, c) in self.component_positions.items():
            pos_to_comp[(r, c)] = comp_idx

        header = "    " + " ".join(f"{c:>2d}" for c in range(self.grid_size))
        print(header)
        print("   " + "---" * self.grid_size)
        for r in range(self.grid_size):
            row_str = f"{r:>2d}|"
            for c in range(self.grid_size):
                if (r, c) in pos_to_comp:
                    row_str += f" {pos_to_comp[(r, c)]:>2d}"
                else:
                    row_str += "  ."
            print(row_str)
        print()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _generate_random_connectivity(self) -> List[Tuple[int, int]]:
        """
        Generate a random connected graph over num_components nodes.

        Strategy:
        1. Build a random spanning tree by shuffling nodes and connecting each
           new node to a randomly chosen previously-visited node. This guarantees
           connectivity with exactly (K - 1) edges.
        2. Add additional random edges until the total count reaches
           approximately 1.5 × (K - 1), simulating the moderate connectivity
           density typical of real netlists.

        Returns
        -------
        edges : list of (int, int)
            Sorted edge list where i < j for each (i, j).
        """
        K = self.num_components

        # Step 1: Random spanning tree via random permutation walk
        nodes = list(range(K))
        self._rng.shuffle(nodes)
        tree_edges = set()
        for idx in range(1, K):
            parent = nodes[int(self._rng.integers(0, idx))]
            edge = (min(nodes[idx], parent), max(nodes[idx], parent))
            tree_edges.add(edge)

        # Step 2: Add random edges to increase density
        target_count = int(round(1.5 * (K - 1)))

        all_possible = [
            (i, j) for i in range(K) for j in range(i + 1, K)
            if (i, j) not in tree_edges
        ]
        self._rng.shuffle(all_possible)

        edges = set(tree_edges)
        for e in all_possible:
            if len(edges) >= target_count:
                break
            edges.add(e)

        return sorted(edges)

    def _max_possible_wire_length(self) -> float:
        """
        Upper bound on total wire length: every edge at maximum Manhattan distance.

        On an N×N grid, the maximum Manhattan distance between any two cells
        is 2 × (N - 1) (opposite corners).

        Returns
        -------
        max_wl : float
        """
        return len(self.edges) * 2.0 * (self.grid_size - 1)
