"""Experiment design, held-out metrics and exhaustive benchmarks."""
from dataclasses import asdict, dataclass, replace
from itertools import combinations
from math import sqrt
from time import perf_counter

import networkx as nx
import numpy as np
from scipy.stats import t as student_t

from .model import Dynamics, Simulator, initial_states
from .selection import candidate_pool, exhaustive, search


@dataclass(frozen=True)
class Design:
    seed: int = 4352
    a_share: float = 0.70
    k: int = 4
    train: int = 10
    test: int = 80
    pool: int = 60
    pair_width: int = 12
    mixing: float = 0.20
    block_size: int = 20


def mean_interval(values):
    """Student interval for the mean over independent initializations."""
    values = np.asarray(values)
    mean = float(values.mean())
    radius = float(student_t.ppf(.975, len(values) - 1) * values.std(ddof=1) / sqrt(len(values)))
    return [mean - radius, mean + radius]


def wilson(successes, n):
    z = 1.959963984540054
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2*n)) / denom
    half = z * sqrt(p*(1-p)/n + z**2/(4*n**2)) / denom
    return [max(0., center-half), min(1., center+half)]


def outcomes(shares, window):
    tail = shares[-window:].mean(axis=0)
    above = shares > 0.5
    hits = above.any(axis=0)
    first = above.argmax(axis=0)
    times = [int(t) if hit else None for t, hit in zip(first, hits)]
    return {
        "mean_tail_share": float(tail.mean()), "share_ci95": mean_interval(tail),
        "takeover_rate": float(hits.mean()), "takeover_ci95": wilson(hits.sum(), len(hits)),
        "mean_time_if_takeover": float(first[hits].mean()) if hits.any() else None,
        "tail_by_trial": tail.tolist(), "first_takeover_by_trial": times,
        "mean_share_by_step": shares.mean(axis=1).tolist(),
    }


def run(graph, d, dynamics, eligible=None, *, compiled=False):
    """Select ex ante, evaluate on fresh trials. All methods see the same test states."""
    eligible = sorted(set(graph if eligible is None else eligible))
    if not set(eligible) <= set(graph) or not 0 <= d.k <= len(eligible):
        raise ValueError("Invalid eligible nodes or k")
    if d.train < 1 or d.test < 2 or d.pool < max(1, d.k) or d.pair_width < 0:
        raise ValueError("Require train >= 1, test >= 2, pool >= max(1,k), pair_width >= 0")
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(d.seed).spawn(4)]
    train = initial_states(len(graph), d.a_share, d.train, streams[0])
    test = initial_states(len(graph), d.a_share, d.test, streams[1])
    sim = Simulator(graph, dynamics)
    pool = candidate_pool(graph, eligible, d.pool, streams[2])
    # One upper bound for every model-based selector. Include room for local search.
    limit = 1 + sum(len(pool)-i for i in range(d.k)) + d.k * (d.pair_width + len(pool))
    result = {"design": asdict(d), "dynamics": asdict(dynamics), "nodes": len(graph),
              "edges": graph.number_of_edges(), "initial_b_count": int(test[:, 0].sum()),
              "candidate_pool": pool, "search_score_limit": limit, "methods": {}}

    def objective(nodes):
        return sim.score(nodes, train)

    if compiled:
        if graph.is_multigraph():
            raise ValueError("Compiled scoring requires a simple undirected graph")
        from .fast_score import training_score
        objective = training_score(sim, train)
        # Exclude one-time JIT compilation from selector timings.
        if objective(()) != sim.score((), train):
            raise RuntimeError("Compiled and reference training scores disagree")
        result["training_backend"] = "numba"
    for method in ["unseeded", "random", "degree", "pagerank", "greedy", "singles_swaps", "pairs_swaps"]:
        t0 = perf_counter()
        calls, trace, random_sets = 0, [], None
        if method == "unseeded":
            seeds = []
        elif method == "random":
            random_sets = [sorted(streams[3].choice(eligible, d.k, replace=False).tolist())
                           for _ in range(d.test)]
            seeds = None
        elif method in ("degree", "pagerank"):
            rank = dict(graph.degree()) if method == "degree" else nx.pagerank(graph)
            seeds = sorted(sorted(eligible, key=lambda v: (-rank[v], v))[:d.k])
        else:
            seeds, calls, trace = search(graph, pool, d.k, objective, limit,
                                         pairs=method == "pairs_swaps", swaps=method != "greedy",
                                         pair_width=d.pair_width)
        search_s = perf_counter() - t0
        t0 = perf_counter()
        if random_sets is None:
            trajectory = sim.trajectory(seeds, test)
        else:
            trajectory = np.hstack([sim.trajectory(s, test[:, j:j+1]) for j, s in enumerate(random_sets)])
        result["methods"][method] = {
            **outcomes(trajectory, dynamics.window), "seeds": seeds, "random_sets": random_sets,
            "training_scores": calls, "training_rollouts": calls * d.train, "trace": trace,
            "selection_seconds": search_s, "evaluation_seconds": perf_counter() - t0,
        }
    ours = np.array(result["methods"]["pairs_swaps"]["tail_by_trial"])
    for stats in result["methods"].values():
        delta = ours - stats["tail_by_trial"]
        stats["pairs_minus_method"] = float(delta.mean())
        stats["paired_difference_ci95"] = mean_interval(delta)
    return result


def scenarios(d, dynamics):
    yield "reference", d, dynamics
    for name, key, value in [
        ("a60", "a_share", .60), ("a80", "a_share", .80),
        ("k2", "k", 2), ("k8", "k", 8),
        ("mix05", "mixing", .05), ("mix50", "mixing", .50),
        ("replicate2", "seed", d.seed+1), ("replicate3", "seed", d.seed+2),
    ]:
        yield name, replace(d, **{key: value}), dynamics
    for name, key, value in [
        ("memory0", "memory", 0.), ("memory85", "memory", .85),
        ("threshold50", "threshold", .50), ("threshold75", "threshold", .75),
    ]:
        yield name, d, replace(dynamics, **{key: value})


def exact_examples():
    """Enumerate both seed subsets and every possible initial 6A:2B assignment."""
    d = Dynamics()
    benchmarks = {}
    initial = np.zeros((8, 28), dtype=bool)
    for j, pair in enumerate(combinations(range(8), 2)):
        initial[list(pair), j] = True
    for label, graph in [("cycle", nx.cycle_graph(8)), ("barbell", nx.barbell_graph(4, 0)),
                         ("wheel", nx.wheel_graph(8))]:
        sim = Simulator(graph, d)
        def score(nodes):
            return sim.score(nodes, initial)
        optimum, best = exhaustive(graph, 2, score)
        rows = {"optimum": {"seeds": optimum, "share": best}}
        for method, pairs, swaps in [("greedy", False, False), ("singles_swaps", False, True),
                                     ("pairs_swaps", True, True)]:
            nodes, calls, trace = search(graph, graph, 2, score, 100, pairs=pairs, swaps=swaps,
                                         pair_width=28)
            rows[method] = {"seeds": nodes, "share": score(nodes), "scores": calls, "trace": trace}
        benchmarks[label] = rows
    graph = nx.Graph([(0, 1), (1, 2)])
    graph.add_node(3)
    start = np.array([[0], [0], [0], [1]], dtype=bool)
    sim = Simulator(graph, d)
    scores = [float(sim.score(nodes, start)) for nodes in [(), (0,), (2,), (0, 2)]]
    return {"dynamics": asdict(d), "tiny_graphs": benchmarks, "witness_scores": scores}
