"""
FRAUD DETECTOR - Pipeline complet (Transaction Level)
Graph features + CSV features mubashira
"""

import csv
from collections import defaultdict
from data_loader  import load_network
from basic_tests  import (compute_basic_features, compute_edge_basic_features,
                           global_normalize, global_normalize_edges)
from pathfinder   import compute_edge_path_features
from netemd       import compute_netemd_features, compute_edge_netemd_features
from localisation import compute_localisation_features, compute_edge_localisation_features


class FraudDetector:

    def __init__(self, verbose=True):
        self.verbose        = verbose
        self.G_             = None
        self.transactions_  = None
        self.mapping_       = None
        self.edge_features_ = None
        self.trans_dataset_ = None

    def load_from_csv(self, csv_path):
        self.G_, self.transactions_, self.mapping_ = load_network(
            csv_path, verbose=self.verbose
        )
        return self.G_

    def extract_edge_features(self):
        G = self.G_

        if self.verbose:
            print("\n" + "="*44)
            print("  EXTRACTION DES FEATURES (EDGE LEVEL)   ")
            print("="*44)

        node_basic    = global_normalize(compute_basic_features(G, self.verbose))
        node_netemd   = compute_netemd_features(G, self.verbose)
        node_spectral = compute_localisation_features(G, self.verbose)

        edge_basic    = global_normalize_edges(
                            compute_edge_basic_features(G, node_basic, self.verbose))
        edge_path     = compute_edge_path_features(G, self.verbose)
        edge_netemd   = compute_edge_netemd_features(G, node_netemd, self.verbose)
        edge_spectral = compute_edge_localisation_features(G, node_spectral, self.verbose)

        self.edge_features_ = {}
        for u, v, _ in G.edges(data=True):
            key    = (u, v)
            merged = {}
            merged.update(edge_basic.get(key, {}))
            merged.update(edge_path.get(key, {}))
            merged.update(edge_netemd.get(key, {}))
            merged.update(edge_spectral.get(key, {}))
            self.edge_features_[key] = merged

        if self.verbose:
            n_f = len(next(iter(self.edge_features_.values()))) if self.edge_features_ else 0
            print(f"\n   Total: {len(self.edge_features_)} edges x {n_f} graph features")

        return self.edge_features_

    def build_transaction_dataset(self):
        """
        kol transaction = graph features + CSV features mubashira + label sahi7
        """
        if self.verbose:
            print("\n[*] Construction du dataset transaction-level...")

        acc_to_id = self.mapping_['acc_to_id']
        self.trans_dataset_ = []

        # CSV features keys (kol shi zad f data_loader)
        csv_feat_keys = [
            'amount_paid', 'amount_received', 'amount_ratio',
            'payment_format', 'payment_currency', 'receiving_currency',
            'currency_match', 'same_account', 'same_bank',
            'sender_amount_zscore', 'sender_freq',
            'round_amount_flag', 'is_reinvestment'
        ]

        fraud_count  = 0
        normal_count = 0
        missing      = 0

        for trans in self.transactions_:
            u = acc_to_id.get(trans['from'])
            v = acc_to_id.get(trans['to'])

            if u is None or v is None:
                missing += 1
                continue

            edge_feats = self.edge_features_.get((u, v), {})
            if not edge_feats:
                missing += 1
                continue

            label = int(trans.get('is_fraud', 0))

            # merge: graph features + CSV features
            row_data = {
                'from_node':    u,
                'to_node':      v,
                'from_account': trans.get('from_account', 'UNK'),
                'to_account':   trans.get('to_account',   'UNK'),
                'from_bank':    trans.get('from_bank',    'UNK'),
                'to_bank':      trans.get('to_bank',      'UNK'),
                'year':         trans.get('year',     0),
                'month':        trans.get('month',    0),
                'day':          trans.get('day',      0),
                'hour':         trans.get('hour',     0),
                'minute':       trans.get('minute',   0),
                'is_night':     trans.get('is_night', 0),
            }

            # CSV features mubashira
            for k in csv_feat_keys:
                row_data[k] = trans.get(k, 0.0)

            # graph features
            row_data.update(edge_feats)

            row_data['label'] = label

            self.trans_dataset_.append(row_data)

            if label == 1: fraud_count  += 1
            else:          normal_count += 1

        total = len(self.trans_dataset_)
        if self.verbose:
            print(f"   -> {total} transactions dans le dataset")
            print(f"   -> Fraud  : {fraud_count} ({100*fraud_count/total:.2f}%)")
            print(f"   -> Normal : {normal_count}")
            if missing > 0:
                print(f"   -> Ignores: {missing}")

        return self.trans_dataset_

    def save_edge_dataset(self, output_path="final_edge_dataset.csv"):
        if self.edge_features_ is None:
            self.extract_edge_features()
        if self.trans_dataset_ is None:
            self.build_transaction_dataset()

        if self.verbose:
            print(f"\n[*] Sauvegarde -> {output_path}...")

        if not self.trans_dataset_:
            print("   [!] Dataset vide!")
            return

        headers = list(self.trans_dataset_[0].keys())

        try:
            with open(output_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=headers)
                writer.writeheader()
                count = 0
                for row in self.trans_dataset_:
                    writer.writerow(row)
                    count += 1
                    if self.verbose and count % 50000 == 0:
                        print(f"   -> {count} lignes...", end='\r')

            if self.verbose:
                print(f"\n   {count} transactions sauvegardees -> {output_path}")

        except Exception as e:
            print(f"Erreur sauvegarde: {e}")

    def run(self, csv_path, output_path="final_edge_dataset.csv"):
        self.load_from_csv(csv_path)
        self.extract_edge_features()
        self.build_transaction_dataset()
        self.save_edge_dataset(output_path)
        print("\n Pipeline termine avec succes !")