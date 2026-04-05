"""
PATHFINDER - Detection des flux suspects (Node + Edge level)
Beam Search - mnasat l i3 11th + 12GB RAM
"""

import numpy as np
from collections import defaultdict
import config


class PathFinder:

    def __init__(self, beam_width=3000, min_len=3, max_len=5, threshold=0.99):
        self.beam_width = beam_width
        self.min_len    = min_len
        self.max_len    = max_len
        self.threshold  = threshold

    def find_heavy_paths(self, G):
        all_weights = [d['weight'] for u, v, d in G.edges(data=True) if 'weight' in d]
        if not all_weights:
            return defaultdict(float), defaultdict(float)

        weight_limit = np.percentile(all_weights, self.threshold * 100)
        node_scores  = defaultdict(float)
        edge_scores  = defaultdict(float)

        for length in range(self.min_len, self.max_len + 1):
            paths = self._beam_search(G, length, weight_limit)
            for path, score in paths:
                for node in path:
                    node_scores[node] += score
                for i in range(len(path) - 1):
                    edge_scores[(path[i], path[i+1])] += score

        return node_scores, edge_scores

    def _beam_search(self, G, target_len, limit):
        current_paths = []
        for u, v, data in G.edges(data=True):
            w = data.get('weight', 0)
            if w >= limit:
                current_paths.append(([u, v], w))

        current_paths.sort(key=lambda x: x[1], reverse=True)
        current_paths = current_paths[:self.beam_width]

        for _ in range(target_len - 2):
            next_step = []
            for path, fitness in current_paths:
                last_node = path[-1]
                for _, nxt, data in G.out_edges(last_node, data=True):
                    if nxt not in path:
                        w           = data.get('weight', 0)
                        new_fitness = min(fitness, w)
                        if new_fitness >= limit * 0.7:
                            next_step.append((path + [nxt], new_fitness))

            if not next_step: break
            next_step.sort(key=lambda x: x[1], reverse=True)
            current_paths = next_step[:self.beam_width]

        return current_paths

    def get_edge_path_features(self, G):
        _, edge_scores = self.find_heavy_paths(G)
        res = {}
        for u, v, _ in G.edges(data=True):
            score = edge_scores.get((u, v), 0.0)
            res[(u, v)] = {
                'path_score': float(score),
                'path_count': 1.0 if score > 0 else 0.0
            }
        return res


def compute_edge_path_features(G, verbose=True):
    if verbose: print("\n[*] PathFinder (edge level)...")
    finder = PathFinder(
        beam_width=config.PATHFINDER.get('beam_width', 3000),
        min_len=config.PATHFINDER.get('min_path_length', 3),
        max_len=config.PATHFINDER.get('max_path_length', 5),
        threshold=config.PATHFINDER.get('heavy_threshold', 0.99)
    )
    res = finder.get_edge_path_features(G)
    if verbose: print(f"   -> {len(res)} edges scored.")
    return res