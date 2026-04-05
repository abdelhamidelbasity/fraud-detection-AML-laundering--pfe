import pandas as pd
import sys

csv_path = sys.argv[1] if len(sys.argv) > 1 else "HI-Small_Trans2.csv"

print(f"[*] Chargement: {csv_path} ...")
df = pd.read_csv(csv_path)

total  = len(df)
fraud  = df['Is Laundering'].sum()
normal = total - fraud
ratio  = (fraud / total) * 100

print(f"\n  Total transactions : {total:,}")
print(f"  Fraud (1)          : {int(fraud):,}")
print(f"  Normal (0)         : {int(normal):,}")
print(f"  Ratio fraud        : {ratio:.4f}%")