"""
DATA LOADER - Lecture du CSV original + Construction du Graph
Format attendu:
Timestamp, From Bank, Account, To Bank, Account.1,
Amount Received, Receiving Currency, Amount Paid,
Payment Currency, Payment Format, Is Laundering
"""

import pandas as pd
import networkx as nx
from collections import defaultdict


def parse_timestamp(ts_str):
    """
    Kanchqo timestamp l 6 colonat:
    year, month, day, hour, minute, is_night
    is_night = 1 ila bin 20:00 o 06:00
    """
    try:
        ts = pd.to_datetime(ts_str)
        is_night = 1 if (ts.hour >= 20 or ts.hour < 6) else 0
        return {
            'year':     ts.year,
            'month':    ts.month,
            'day':      ts.day,
            'hour':     ts.hour,
            'minute':   ts.minute,
            'is_night': is_night
        }
    except:
        return {
            'year': 0, 'month': 0, 'day': 0,
            'hour': 0, 'minute': 0, 'is_night': 0
        }


def load_network(csv_path, verbose=True):
    """
    Kaqra CSV o kabni:
    - G: DiGraph (directed graph)
    - transactions: list dyal kola transaction
    - mapping: acc_to_id, id_to_acc, acc_to_bank
    """
    if verbose:
        print(f"\n[*] Chargement: {csv_path}")

    # --- Lecture CSV ---
    df = pd.read_csv(csv_path)

    if verbose:
        print(f"   -> {len(df)} transactions chargées.")

    # --- Normalisation des colonnes ---
    df.columns = df.columns.str.strip()
    df = df.rename(columns={
        'Account':   'from_account',
        'Account.1': 'to_account',
        'From Bank': 'from_bank',
        'To Bank':   'to_bank',
        'Amount Paid':      'amount',
        'Is Laundering':    'is_fraud',
        'Timestamp':        'timestamp'
    })

    # --- Mapping: account → node_id ---
    # Node = from_bank + "_" + account  (bach ikono frid 3la kola bank)
    acc_to_id = {}
    id_to_acc = {}
    acc_to_bank = {}
    counter = 0

    for _, row in df.iterrows():
        src_key = f"{row['from_bank']}_{row['from_account']}"
        dst_key = f"{row['to_bank']}_{row['to_account']}"

        if src_key not in acc_to_id:
            acc_to_id[src_key] = counter
            id_to_acc[counter] = row['from_account']
            acc_to_bank[counter] = row['from_bank']
            counter += 1

        if dst_key not in acc_to_id:
            acc_to_id[dst_key] = counter
            id_to_acc[counter] = row['to_account']
            acc_to_bank[counter] = row['to_bank']
            counter += 1

    # --- Construction du Graph ---
    G = nx.DiGraph()
    G.add_nodes_from(range(counter))

    transactions = []

    for _, row in df.iterrows():
        src_key = f"{row['from_bank']}_{row['from_account']}"
        dst_key = f"{row['to_bank']}_{row['to_account']}"

        u = acc_to_id[src_key]
        v = acc_to_id[dst_key]

        weight = float(row['amount']) if pd.notna(row['amount']) else 0.0

        # Ila 3endna chi edge binja u o v, kanzido l-weight
        if G.has_edge(u, v):
            G[u][v]['weight'] += weight
            G[u][v]['count']  += 1
        else:
            G.add_edge(u, v, weight=weight, count=1)

        # Parse timestamp
        ts_parts = parse_timestamp(row.get('timestamp', ''))

        transactions.append({
            'from':      src_key,
            'to':        dst_key,
            'from_node': u,
            'to_node':   v,
            'from_account': str(row['from_account']),
            'to_account':   str(row['to_account']),
            'from_bank':    str(row['from_bank']),
            'to_bank':      str(row['to_bank']),
            'amount':    weight,
            'is_fraud':  int(row.get('is_fraud', 0)),
            **ts_parts
        })

    mapping = {
        'acc_to_id':   acc_to_id,
        'id_to_acc':   id_to_acc,
        'acc_to_bank': acc_to_bank
    }

    if verbose:
        print(f"   -> {G.number_of_nodes()} nodes, {G.number_of_edges()} edges dans le graph.")

    return G, transactions, mapping