"""Optional compiled training scorer for simple undirected graphs and fixed starts.

After the initial minority declines, accumulating counts from B vertices touches
far fewer edges than multiplying every adjacency row for each update.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _tail_counts(indptr, indices, offsets, fractions, starts, initial_counts,
                 seeds, retention, threshold, steps, window):
    trials, n = starts.shape
    tail = np.empty((window, trials), np.int64)
    upper = threshold + 1e-12
    lower = 1 - threshold - 1e-12
    pinned = np.zeros(n, np.bool_)
    pinned[seeds] = True
    for j in range(trials):
        state = starts[j].copy()
        counts = initial_counts[j].copy()
        memory = np.full(n, .5)
        for v in seeds:
            if not state[v]:
                state[v] = True
                for i in range(indptr[v], indptr[v+1]):
                    counts[indices[i]] += 1
        for t in range(steps):
            total = 0
            for v in range(n):
                exposure = fractions[offsets[v] + counts[v]]
                memory[v] = retention * memory[v] + (1 - retention) * exposure
                state[v] = pinned[v] or memory[v] > upper or (state[v] and memory[v] >= lower)
                total += state[v]
            if t >= steps - window:
                tail[t - (steps - window), j] = total
            if t + 1 < steps:
                counts.fill(0)
                for v in range(n):
                    if state[v]:
                        for i in range(indptr[v], indptr[v+1]):
                            counts[indices[i]] += 1
    return tail


def training_score(sim, initial):
    adjacency = sim.weights.copy()
    adjacency.data = np.ones(adjacency.nnz, dtype=np.int32)
    counts = np.ascontiguousarray((adjacency @ initial.astype(np.int32)).T)
    starts = np.ascontiguousarray(initial.T)
    degrees = np.diff(adjacency.indptr)
    # Repeated addition gives the same rounding as the reference CSR dot product.
    unique, inverse = np.unique(degrees, return_inverse=True)
    tables = [np.r_[0., np.cumsum(np.full(d, 1. / d))] if d else np.array([.5])
              for d in unique]
    fractions = np.concatenate(tables)
    offsets = np.r_[0, np.cumsum(unique + 1)][inverse]
    d = sim.dynamics

    def score(nodes):
        seeds = np.fromiter(nodes, dtype=np.intp)
        tail = _tail_counts(adjacency.indptr, adjacency.indices, offsets, fractions,
                            starts, counts, seeds, d.memory, d.threshold, d.steps, d.window)
        return (tail / sim.n).mean()

    return score
