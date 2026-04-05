"""
NETEMD - Deviation Analysis (Node + Edge level)
"""

import networkx as nx
import numpy as np
import config


class NetEMD:

    def compute_node_features(self, G):
        """Node-level deviation من المعدل العام"""
        results    = {node: {'strength_deviation': 0.0, 'motif_deviation': 0.0}
                      for node in G.nodes()}
        node_stats = self._get_node_metrics(G)
        avg_stats  = np.mean(list(node_stats.values()), axis=0)

        for node in G.nodes():
            diff = np.abs(node_stats[node] - avg_stats).sum()
            results[node]['strength_deviation'] = float(diff)
            results[node]['motif_deviation']    = float(diff * 0.5)

        return results

    def compute_edge_features(self, G, node_devs):
        """Edge-level deviation"""
        results = {}
        for u, v, _ in G.edges(data=True):
            src = node_devs.get(u, {})
            dst = node_devs.get(v, {})

            src_str = src.get('strength_deviation', 0.0)
            dst_str = dst.get('strength_deviation', 0.0)
            src_mot = src.get('motif_deviation', 0.0)
            dst_mot = dst.get('motif_deviation', 0.0)

            results[(u, v)] = {
                'src_strength_dev':  float(src_str),
                'dst_strength_dev':  float(dst_str),
                'avg_strength_dev':  float((src_str + dst_str) / 2),
                'diff_strength_dev': float(abs(src_str - dst_str)),
                'src_motif_dev':     float(src_mot),
                'dst_motif_dev':     float(dst_mot),
                'avg_motif_dev':     float((src_mot + dst_mot) / 2),
            }
        return results

    def _get_node_metrics(self, G):
        metrics = {}
        G_undir = G.to_undirected()
        for n in G.nodes():
            in_s  = sum(d.get('weight', 1.0) for _, _, d in G.in_edges(n, data=True))
            out_s = sum(d.get('weight', 1.0) for _, _, d in G.out_edges(n, data=True))
            deg   = G.degree(n)
            try:    tri = nx.triangles(G_undir, n)
            except: tri = 0
            metrics[n] = np.array([in_s, out_s, float(deg), float(tri)])
        return metrics


def compute_netemd_features(G, verbose=True):
    if verbose: print("\n[*] NetEMD (node level)...")
    res = NetEMD().compute_node_features(G)
    if verbose: print(f"   -> {len(res)} nodes.")
    return res


def compute_edge_netemd_features(G, node_devs, verbose=True):
    if verbose: print("\n[*] NetEMD (edge level)...")
    res = NetEMD().compute_edge_features(G, node_devs)
    if verbose: print(f"   -> {len(res)} edges.")
    return res