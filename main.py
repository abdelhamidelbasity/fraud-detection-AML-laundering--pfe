"""
MAIN - Transaction Level Fraud Detection Dataset Generator
Usage:
    python main.py                        -> HI-Small_Trans.csv
    python main.py data.csv               -> custom input
    python main.py data.csv output.csv    -> custom input + output
"""

import sys
from detector import FraudDetector


def main():
    print("\n" + "="*50)
    print("  FRAUD DETECTION - DATASET GENERATOR")
    print("  (Transaction Level + CSV Features)")
    print("="*50)

    detector = FraudDetector(verbose=True)

    csv_file    = sys.argv[1] if len(sys.argv) > 1 else "HI-Small_Trans.csv"
    output_file = sys.argv[2] if len(sys.argv) > 2 else "final_edge_dataset.csv"

    try:
        detector.load_from_csv(csv_file)
    except FileNotFoundError:
        print(f"\n Fichier introuvable: '{csv_file}'")
        return
    except Exception as e:
        print(f"\n Erreur chargement: {e}")
        return

    try:
        detector.extract_edge_features()
        detector.build_transaction_dataset()
        detector.save_edge_dataset(output_file)

        print("\n" + "="*50)
        print("  RESUME FINAL")
        print("="*50)

        total  = len(detector.trans_dataset_)
        frauds = sum(1 for t in detector.trans_dataset_ if t['label'] == 1)
        n_cols = len(detector.trans_dataset_[0]) if detector.trans_dataset_ else 0
        # 6 id + 6 ts + 13 csv_feats + graph_feats + 1 label
        n_feat = n_cols - 13

        print(f"  Transactions totales : {total}")
        print(f"  Frauduleuses         : {frauds} ({100*frauds/total:.2f}%)")
        print(f"  Normales             : {total - frauds}")
        print(f"  Features par trans   : {n_feat}")
        print(f"  Colonnes totales     : {n_cols}")
        print(f"\n  Output -> {output_file}")
        print("="*50)

    except Exception as e:
        print(f"\n Erreur: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()