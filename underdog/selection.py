"""Seed selection on a shared training panel with a bounded simulation budget."""
from heapq import nsmallest
from itertools import combinations


class ScoreCache:
    def __init__(self, score, limit):
        self.score = score
        self.limit = limit
        self.values = {}

    def __call__(self, nodes):
        key = frozenset(nodes)
        if key not in self.values:
            if len(self.values) >= self.limit:
                raise ValueError("Search exceeded its score budget")
            self.values[key] = self.score(key)
        return self.values[key]


def candidate_pool(graph, eligible, size, rng):
    ranked = sorted(eligible, key=lambda v: (-graph.degree(v), v))
    if size >= len(ranked):
        return sorted(ranked)
    head = (size + 1) // 2
    sample = rng.choice(ranked[head:], size - head, replace=False)
    return sorted(ranked[:head] + sample.tolist())


def search(graph, pool, k, score, limit, *, pairs=True, swaps=True, pair_width=8):
    """Evaluate all remaining singles. Reserve enough calls to complete additions.

    Pairs must have a positive conditional interaction and beat the best
    singleton gain per seed. Swap refinement uses any remaining score calls.
    """
    pool = sorted(set(pool))
    if not 0 <= k <= len(pool) or not set(pool) <= set(graph):
        raise ValueError("Invalid candidate pool or seed budget")
    single_calls = sum(len(pool) - i for i in range(k))
    if limit < 1 + single_calls:
        raise ValueError(f"Need at least {1 + single_calls} search scores")
    cache = ScoreCache(score, limit)
    chosen = frozenset()
    current = cache(chosen)
    trace = []
    if pairs and k >= 2:
        neighbors = {v: set(graph[v]) for v in pool}
        # Removing up to k selected vertices discards at most k*(p-1) pairs.
        # This prefix preserves every pair the full sort could score.
        prefix = k * (len(pool) - 1) + pair_width
        ranked = nsmallest(prefix, combinations(pool, 2),
                           key=lambda uv: (-len(neighbors[uv[0]] & neighbors[uv[1]]), uv))
    while len(chosen) < k:
        available = [v for v in pool if v not in chosen]
        values = {v: cache(chosen | {v}) for v in available}
        best = max(available, key=values.get)
        action = (best,)
        gain = values[best] - current
        slots = k - len(chosen)
        if pairs and slots >= 2:
            reserve = sum(len(available) - i for i in range(1, slots))
            allowance = min(pair_width, limit - len(cache.values) - reserve)
            for u, v in ranked:
                if allowance <= 0:
                    break
                if u in chosen or v in chosen:
                    continue
                joint = cache(chosen | {u, v})
                allowance -= 1
                synergy = joint + current - values[u] - values[v]
                efficiency = (joint - current) / 2
                if synergy > 1e-12 and efficiency > gain + 1e-12:
                    gain, action = efficiency, (u, v)
        if gain <= 1e-12:
            break
        chosen = chosen.union(action)
        current = cache(chosen)
        trace.append(["add", list(action)])

    while swaps and chosen and len(cache.values) < limit:
        best_set, best_value = chosen, current
        for old in sorted(chosen):
            for new in pool:
                if new in chosen:
                    continue
                trial = (chosen - {old}) | {new}
                if trial not in cache.values and len(cache.values) == limit:
                    continue
                value = cache(trial)
                if value > best_value + 1e-12:
                    best_set, best_value = trial, value
        if best_set == chosen:
            break
        trace.append(["swap", [min(chosen - best_set), min(best_set - chosen)]])
        chosen, current = best_set, best_value
    return sorted(chosen), len(cache.values), trace


def exhaustive(eligible, k, score):
    """Return the best subset up to k and its expected score (tiny graphs)."""
    eligible = sorted(set(eligible))
    if not 0 <= k <= len(eligible):
        raise ValueError("Invalid budget")
    best, value = (), score(())
    for size in range(1, k + 1):
        for subset in combinations(eligible, size):
            candidate = score(subset)
            if candidate > value + 1e-12:
                best, value = subset, candidate
    return best, value
