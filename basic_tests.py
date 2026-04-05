"""
BASIC TESTS - GAW, Degree Z-Score + Features Slokiya Jdida
"""

import numpy as np
from collections import defaultdict


class BasicTests:

    def run_all_tests(self, G):
        """Node-level features"""
        koli_data = {}

        all_degrees = np.array([d for n, d in G.degree()])
        m_deg = np.mean(all_degrees)
        s_deg = np.std(all_degrees)
        if s_deg == 0: s_deg = 1.0

        # --- n7sbaw stats dyal kol node qbel ---
        node_out_amounts  = defaultdict(list)  # mbalagh li bdat men node
        node_in_amounts   = defaultdict(list)  # mbalagh li wslo l node
        node_out_partners = defaultdict(set)   # shkun bdat lihem
        node_in_partners  = defaultdict(set)   # shkun bda liha

        for u, v, d in G.edges(data=True):
            w = d.get('weight', 0.0)
            node_out_amounts[u].append(w)
            node_in_amounts[v].append(w)
            node_out_partners[u].add(v)
            node_in_partners[v].add(u)

        # --- global stats bach n7sbaw deviation ---
        all_amounts = []
        for u, v, d in G.edges(data=True):
            all_amounts.append(d.get('weight', 0.0))
        global_mean = np.mean(all_amounts) if all_amounts else 1.0
        global_std  = np.std(all_amounts)  if all_amounts else 1.0
        if global_std == 0: global_std = 1.0

        for n in G.nodes():
            poids = []
            for _, _, d in G.out_edges(n, data=True):
                if 'weight' in d: poids.append(d['weight'])
            for _, _, d in G.in_edges(n, data=True):
                if 'weight' in d: poids.append(d['weight'])

            if len(poids) == 0:
                koli_data[n] = {
                    "gaw": 0.0, "gaw10": 0.0, "gaw20": 0.0,
                    "degree_zscore": 0.0,
                    # features jdida
                    "fan_out":          0.0,
                    "fan_in":           0.0,
                    "fan_ratio":        0.0,
                    "out_amount_mean":  0.0,
                    "in_amount_mean":   0.0,
                    "amount_deviation": 0.0,
                    "out_in_ratio":     0.0,
                    "n_unique_out":     0.0,
                    "n_unique_in":      0.0,
                    "concentration":    0.0,
                }
                continue

            p_arr = np.clip(np.array(poids), 1e-10, None)
            gaw   = np.exp(np.mean(np.log(p_arr)))
            n10   = max(1, int(0.1 * len(p_arr)))
            gaw10 = np.exp(np.mean(np.log(np.sort(p_arr)[-n10:])))
            n20   = max(1, int(0.2 * len(p_arr)))
            gaw20 = np.exp(np.mean(np.log(np.sort(p_arr)[-n20:])))
            z_score = abs((G.degree(n) - m_deg) / s_deg)

            # --- features jdida ---
            out_amounts = node_out_amounts[n]
            in_amounts  = node_in_amounts[n]
            n_out       = len(node_out_partners[n])
            n_in        = len(node_in_partners[n])

            out_mean = np.mean(out_amounts) if out_amounts else 0.0
            in_mean  = np.mean(in_amounts)  if in_amounts  else 0.0

            # fan_ratio: ila n_out >> n_in = kaysender l bzaf d nas = mshboh
            fan_ratio = n_out / (n_in + 1e-10)

            # amount_deviation: bash nshof ila lmbalagh b3id 3la lmo3adal l3am
            amount_deviation = abs(np.mean(poids) - global_mean) / global_std

            # out_in_ratio: nsbat lmablagh lkharij / ldakhil
            total_out = sum(out_amounts) if out_amounts else 0.0
            total_in  = sum(in_amounts)  if in_amounts  else 0.0
            out_in_ratio = total_out / (total_in + 1e-10)

            # concentration: ila kaysender flas l wa7ad fqat = mshboh
            # n7sbaw herfindahl index (kima tarkiz lmablagh)
            if out_amounts and len(out_amounts) > 1:
                total = sum(out_amounts) + 1e-10
                shares = [a / total for a in out_amounts]
                concentration = sum(s**2 for s in shares)
            else:
                concentration = 1.0  # wa7ad = concentration kamla

            koli_data[n] = {
                "gaw":              float(gaw),
                "gaw10":            float(gaw10),
                "gaw20":            float(gaw20),
                "degree_zscore":    float(z_score),
                # features jdida
                "fan_out":          float(n_out),
                "fan_in":           float(n_in),
                "fan_ratio":        float(fan_ratio),
                "out_amount_mean":  float(out_mean),
                "in_amount_mean":   float(in_mean),
                "amount_deviation": float(amount_deviation),
                "out_in_ratio":     float(out_in_ratio),
                "n_unique_out":     float(n_out),
                "n_unique_in":      float(n_in),
                "concentration":    float(concentration),
            }

        return koli_data

    def compute_edge_features(self, G, node_feats):
        """Edge-level features men node features"""
        edge_data = {}

        # --- global stats dyal edges ---
        all_weights = [d.get('weight', 0.0) for _, _, d in G.edges(data=True)]
        global_mean = np.mean(all_weights) if all_weights else 1.0
        global_std  = np.std(all_weights)  if all_weights else 1.0
        if global_std == 0: global_std = 1.0

        for u, v, d in G.edges(data=True):
            src    = node_feats.get(u, {})
            dst    = node_feats.get(v, {})
            weight = d.get('weight', 0.0)

            src_gaw   = src.get('gaw', 0.0)
            dst_gaw   = dst.get('gaw', 0.0)
            gaw_ratio = src_gaw / (dst_gaw + 1e-10)
            weight_dev = abs(weight - src_gaw) / (src_gaw + 1e-10)

            # --- features jdida 3la level dyal edge ---

            # amount_zscore: bash lmbalagh b3id 3la lmo3adal?
            amount_zscore = abs(weight - global_mean) / global_std

            # same_direction_flow: src kaysender bzaf o dst kaysT9bel bzaf
            src_out_mean = src.get('out_amount_mean', 0.0)
            dst_in_mean  = dst.get('in_amount_mean',  0.0)
            flow_anomaly = abs(weight - src_out_mean) / (src_out_mean + 1e-10)

            # fan_asymmetry: src kaysender l bzaf lkhin dst
            src_fan_ratio = src.get('fan_ratio', 0.0)
            dst_fan_ratio = dst.get('fan_ratio', 0.0)
            fan_diff      = abs(src_fan_ratio - dst_fan_ratio)

            # concentration asymmetry
            src_conc = src.get('concentration', 0.0)
            dst_conc = dst.get('concentration', 0.0)

            # round amount flag: mbalagh mstdir = mshboh (1000, 5000, etc.)
            round_flag = 1.0 if (weight > 0 and weight % 100 == 0) else 0.0

            edge_data[(u, v)] = {
                'amount':             float(weight),
                'weight_dev':         float(weight_dev),
                'src_gaw':            float(src_gaw),
                'src_gaw10':          float(src.get('gaw10', 0.0)),
                'src_gaw20':          float(src.get('gaw20', 0.0)),
                'src_degree_z':       float(src.get('degree_zscore', 0.0)),
                'dst_gaw':            float(dst_gaw),
                'dst_gaw10':          float(dst.get('gaw10', 0.0)),
                'dst_gaw20':          float(dst.get('gaw20', 0.0)),
                'dst_degree_z':       float(dst.get('degree_zscore', 0.0)),
                'gaw_ratio':          float(gaw_ratio),
                'degree_sum':         float(src.get('degree_zscore', 0.0) + dst.get('degree_zscore', 0.0)),
                # features jdida
                'amount_zscore':      float(amount_zscore),
                'flow_anomaly':       float(flow_anomaly),
                'src_fan_ratio':      float(src_fan_ratio),
                'dst_fan_ratio':      float(dst_fan_ratio),
                'fan_diff':           float(fan_diff),
                'src_concentration':  float(src_conc),
                'dst_concentration':  float(dst_conc),
                'conc_diff':          float(abs(src_conc - dst_conc)),
                'src_out_in_ratio':   float(src.get('out_in_ratio', 0.0)),
                'dst_out_in_ratio':   float(dst.get('out_in_ratio', 0.0)),
                'src_amount_dev':     float(src.get('amount_deviation', 0.0)),
                'dst_amount_dev':     float(dst.get('amount_deviation', 0.0)),
                'round_amount_flag':  float(round_flag),
            }

        return edge_data


def compute_basic_features(G, verbose=True):
    if verbose: print("\n[*] Basic Features (node level)...")
    res = BasicTests().run_all_tests(G)
    if verbose: print(f"   -> {len(res)} nodes.")
    return res


def compute_edge_basic_features(G, node_feats, verbose=True):
    if verbose: print("\n[*] Basic Features (edge level)...")
    res = BasicTests().compute_edge_features(G, node_feats)
    if verbose: print(f"   -> {len(res)} edges.")
    return res


def global_normalize(feat_dict):
    if not feat_dict: return feat_dict
    keys = list(next(iter(feat_dict.values())).keys())
    for k in keys:
        arr = np.array([feat_dict[n][k] for n in feat_dict])
        m, s = arr.mean(), arr.std()
        if s == 0: s = 1.0
        for n in feat_dict:
            feat_dict[n][k] = (feat_dict[n][k] - m) / s
    return feat_dict


def global_normalize_edges(edge_dict):
    if not edge_dict: return edge_dict
    keys = list(next(iter(edge_dict.values())).keys())
    for k in keys:
        arr = np.array([edge_dict[e][k] for e in edge_dict])
        m, s = arr.mean(), arr.std()
        if s == 0: s = 1.0
        for e in edge_dict:
            edge_dict[e][k] = (edge_dict[e][k] - m) / s
    return edge_dict