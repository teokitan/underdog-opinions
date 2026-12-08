"""Synchronous binary diffusion. Array columns are independent initializations."""
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix


@dataclass(frozen=True)
class Dynamics:
    memory: float = 0.6
    threshold: float = 0.6
    steps: int = 20
    window: int = 5

    def __post_init__(self):
        if not 0 <= self.memory < 1 or not 0.5 <= self.threshold <= 1:
            raise ValueError("Require 0 <= memory < 1 and 0.5 <= threshold <= 1")
        if not 1 <= self.window <= self.steps:
            raise ValueError("Require 1 <= window <= steps")


def block_graph(block_size=20, mixing=0.2, seed=4352):
    """Three equal communities, expected degree five across mixing levels."""
    if block_size < 6 or not 0 <= mixing <= 1:
        raise ValueError("Require block_size >= 6 and mixing in [0, 1]")
    p_out = 5 * mixing / (2 * block_size)
    p_in = 5 * (1 - mixing) / (block_size - 1)
    probs = np.full((3, 3), p_out)
    np.fill_diagonal(probs, p_in)
    return nx.stochastic_block_model([block_size] * 3, probs.tolist(), seed=seed)


def facebook_graph(path: Path):
    graph = nx.read_edgelist(path, nodetype=int, data=False)
    if (set(graph) != set(range(4039)) or graph.number_of_edges() != 88234
            or nx.number_of_selfloops(graph)):
        raise ValueError("Expected the full undirected SNAP facebook_combined edge list")
    return graph


def initial_states(n, a_share, trials, rng):
    """Uniformly choose an exact number of initial B nodes before seeding."""
    if n < 1 or trials < 1 or not 0.5 < a_share <= 1:
        raise ValueError("Require positive sizes and an initial A majority")
    b_count = min(round(n * (1 - a_share)), (n - 1) // 2)
    states = np.zeros((n, trials), dtype=bool)
    for j in range(trials):
        states[rng.choice(n, b_count, replace=False), j] = True
    return states


class Simulator:
    def __init__(self, graph, dynamics):
        self.n = len(graph)
        if set(graph) != set(range(self.n)) or not self.n or graph.is_directed():
            raise ValueError("Expected a nonempty undirected graph labeled 0 through n-1")
        adjacency = nx.to_scipy_sparse_array(graph, nodelist=range(self.n), weight=None,
                                             format="csr", dtype=float)
        degree = np.asarray(adjacency.sum(axis=1)).ravel()
        self.isolates = degree == 0
        self.weights = csr_matrix(adjacency.multiply((1 / np.maximum(degree, 1))[:, None]))
        self.dynamics = dynamics

    def trajectory(self, seeds, initial):
        state = np.array(initial, dtype=bool, copy=True)
        if state.ndim != 2 or state.shape[0] != self.n or state.shape[1] == 0:
            raise ValueError("Expected a node-by-trial array")
        seed_ids = list(seeds)
        if any(v < 0 or v >= self.n for v in seed_ids):
            raise ValueError("Seed outside graph")
        state[seed_ids] = True
        memory = np.full(state.shape, 0.5)
        d = self.dynamics
        shares = np.empty((d.steps + 1, state.shape[1]))
        shares[0] = state.mean(axis=0)
        # Strict threshold with a tolerance for roundoff at exact ties.
        upper = d.threshold + 1e-12
        lower = 1 - d.threshold - 1e-12
        for t in range(1, d.steps + 1):
            exposure = self.weights @ state
            exposure[self.isolates] = 0.5
            memory = d.memory * memory + (1 - d.memory) * exposure
            state = (memory > upper) | (state & (memory >= lower))
            state[seed_ids] = True
            shares[t] = state.mean(axis=0)
        return shares

    def score(self, seeds, initial):
        return self.trajectory(seeds, initial)[-self.dynamics.window:].mean()
