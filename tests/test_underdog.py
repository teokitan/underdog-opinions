"""Regression tests for dynamics, seed interactions and held-out measurements."""
import unittest
from importlib.util import find_spec

import networkx as nx
import numpy as np

from underdog.experiment import Design, outcomes, run
from underdog.model import Dynamics, Simulator, initial_states
from underdog.selection import exhaustive, search


class DiffusionTests(unittest.TestCase):
    def test_sync_allows_cycle_and_tail_objective(self):
        sim = Simulator(nx.path_graph(3), Dynamics(0, .5, 3, 2))
        start = np.array([[0], [1], [0]])
        np.testing.assert_allclose(sim.trajectory([], start)[:, 0], [1/3, 2/3, 1/3, 2/3])
        self.assertAlmostEqual(sim.score([], start), .5)
        np.testing.assert_array_equal(start[:, 0], [0, 1, 0])

    def test_memory_delays_switch_and_retains_ties(self):
        sim = Simulator(nx.path_graph(2), Dynamics(.5, .75, 2, 1))
        np.testing.assert_array_equal(sim.trajectory([0], [[0], [0]])[:, 0], [.5, .5, 1])

    def test_committed_nodes_and_isolates(self):
        graph = nx.path_graph(4)
        graph.add_nodes_from([4, 5])
        sim = Simulator(graph, Dynamics(0, .75, 2, 1))
        np.testing.assert_allclose(sim.trajectory([1], [[0], [0], [0], [0], [1], [0]])[:, 0],
                                   [2/6, 3/6, 3/6])

    def test_positive_pair_interaction_and_eligibility(self):
        graph = nx.path_graph(3)
        graph.add_node(3)
        sim = Simulator(graph, Dynamics())
        score = lambda seeds: sim.score(seeds, [[0], [0], [0], [1]])
        self.assertEqual([score(x) for x in [[], [0], [2], [0, 2]]], [.25, .5, .5, 1.])
        seeds, calls, trace = search(graph, [0, 2], 2, score, 10)
        self.assertEqual((seeds, trace), ([0, 2], [["add", [0, 2]]]))
        self.assertLessEqual(calls, 10)
        self.assertEqual(exhaustive([0, 2], 2, score), ((0, 2), 1.0))

    @unittest.skipUnless(find_spec("numba"), "optional compiled scorer")
    def test_compiled_score_matches_reference(self):
        from underdog.fast_score import training_score

        graph = nx.cycle_graph(7)
        graph.add_node(7)
        starts = initial_states(8, .625, 6, np.random.default_rng(4352))
        for dynamics in (Dynamics(), Dynamics(0., .5, 5, 5), Dynamics(.5, .75, 2, 1)):
            sim = Simulator(graph, dynamics)
            score = training_score(sim, starts)
            for seeds in ([], [0], [0, 2], [2, 7]):
                self.assertEqual(score(seeds), sim.score(seeds, starts))

    def test_optimum_can_use_less_than_budget(self):
        scores = {(): .2, (0,): .6, (1,): .4, (0, 1): .5}
        self.assertEqual(exhaustive([0, 1], 2, lambda s: scores[tuple(s)]), ((0,), .6))

    def test_initial_majority_with_rounding(self):
        for n in range(1, 20):
            states = initial_states(n, .51, 5, np.random.default_rng(2))
            self.assertTrue(np.all(states.sum(axis=0) < n / 2))

    def test_takeover_ties_and_censoring(self):
        stats = outcomes(np.array([[.5, .6, .4], [.5, .4, .5], [.6, .4, .5]]), 2)
        self.assertEqual(stats["first_takeover_by_trial"], [2, 0, None])
        self.assertEqual(stats["mean_time_if_takeover"], 1)
        self.assertAlmostEqual(stats["takeover_rate"], 2/3)

    def test_search_uses_budget_and_swaps(self):
        scores = {(0, 1): .3, (0, 2): .29, (1, 2): .9}
        def score(s):
            if len(s) < 2:
                return sum([.2, .1, .1][i] for i in s)
            return scores[tuple(sorted(s))]
        seeds, calls, trace = search(nx.path_graph(3), range(3), 2, score, 7, pairs=False)
        self.assertEqual(seeds, [1, 2])
        self.assertIn(["swap", [0, 2]], trace)
        self.assertLessEqual(calls, 7)

    def test_held_out_experiment_repeatable(self):
        graph = nx.path_graph(7)
        d = Design(k=1, train=2, test=6, pool=3)
        a, b = (run(graph, d, Dynamics(), [2, 3, 4, 5]) for _ in range(2))
        for name, stats in a["methods"].items():
            self.assertEqual(stats["tail_by_trial"], b["methods"][name]["tail_by_trial"])
            for seeds in stats["random_sets"] or [stats["seeds"]]:
                self.assertTrue(set(seeds) <= {2, 3, 4, 5})
                self.assertLessEqual(len(seeds), 1)


if __name__ == "__main__":
    unittest.main()
