"""
LOCALISATION - Spectral Analysis (Node + Edge level)
"""

import networkx as nx
import numpy as np
from scipy.sparse.linalg import eigsh
import config


class LocalisationMeasures:

    def __init__(self, n_vectors=5):
        self.n_vectors = n_vectors

    def compute_node_features(self, G):
        res     = {n: {'ipr': 0.0, 'sign': 0.0, 'contrib': 0.0} for n in G.nodes()}
        G_undir = G.to_undirected()
        n_nodes = G_undir.number_of_nodes()
        if n_nodes < 4: return res

        try:
            A = nx.to_scipy_sparse_array(G_undir, weight='weight')
        except:
            return res

        k_val = min(self.n_vectors, n_nodes - 2)
        try:
            _, vec_p = eigsh(A, k=k_val, which='LM')
        except:
            return res

        nodes_list = list(G.nodes())

        for i in range(vec_p.shape[1]):
            v = vec_p[:, i]

            # IPR
            ipr_v  = v ** 4
            ipr_v /= (ipr_v.sum() + 1e-10)

            # Sign anomaly
            sign_sc = np.zeros_like(v)
            pos, neg = np.sum(v > 0), np.sum(v < 0)
            if pos < neg:   sign_sc[v > 0] = 1.0
            elif neg < pos: sign_sc[v < 0] = 1.0

            # Contribution top 90%
            abs_v      = np.abs(v)
            idx_sorted = np.argsort(abs_v)[::-1]
            cum        = np.cumsum(abs_v[idx_sorted])
            limit      = np.searchsorted(cum, 0.9 * cum[-1])
            contrib_sc = np.zeros_like(v)
            contrib_sc[idx_sorted[:limit + 1]] = 1.0

            for j, n in enumerate(nodes_list):
                res[n]['ipr']    += float(ipr_v[j])
                res[n]['sign']   += float(sign_sc[j])
                res[n]['contrib'] += float(contrib_sc[j])

        return res

    def compute_edge_features(self, G, node_spectral):
        results = {}
        for u, v, _ in G.edges(data=True):
            src = node_spectral.get(u, {})
            dst = node_spectral.get(v, {})

            src_ipr = src.get('ipr', 0.0)
            dst_ipr = dst.get('ipr', 0.0)
            src_ctr = src.get('contrib', 0.0)
            dst_ctr = dst.get('contrib', 0.0)

            results[(u, v)] = {
                'src_ipr':     float(src_ipr),
                'dst_ipr':     float(dst_ipr),
                'max_ipr':     float(max(src_ipr, dst_ipr)),
                'avg_ipr':     float((src_ipr + dst_ipr) / 2),
                'src_sign':    float(src.get('sign', 0.0)),
                'dst_sign':    float(dst.get('sign', 0.0)),
                'src_contrib': float(src_ctr),
                'dst_contrib': float(dst_ctr),
                'max_contrib': float(max(src_ctr, dst_ctr)),
            }
        return results


def compute_localisation_features(G, verbose=True):
    if verbose: print(f"\n[*] Spectral Analysis (node level) - {len(G)} nodes...")
    res = LocalisationMeasures(
        n_vectors=config.LOCALISATION.get('n_eigenvectors', 5)
    ).compute_node_features(G)
    if verbose: print("   -> Terminé.")
    return res


def compute_edge_localisation_features(G, node_spectral, verbose=True):
    if verbose: print("\n[*] Spectral Analysis (edge level)...")
    res = LocalisationMeasures().compute_edge_features(G, node_spectral)
    if verbose: print(f"   -> {len(res)} edges.")
    return res