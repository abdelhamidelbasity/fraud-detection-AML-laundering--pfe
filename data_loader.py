"""
DATA LOADER - Transaction Level + CSV Features Mubashira
Format attendu:
Timestamp, From Bank, Account, To Bank, Account.1,
Amount Received, Receiving Currency, Amount Paid,
Payment Currency, Payment Format, Is Laundering
"""

import pandas as pd
import networkx as nx
import numpy as np
from collections import defaultdict


def parse_timestamp(ts_str):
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


# mapping dyal payment format l nombre
PAYMENT_FORMAT_MAP = {
    'reinvestment': 0,
    'cheque':       1,
    'credit card':  2,
    'wire':         3,
    'ach':          4,
    'cash':         5,
    'bitcoin':      6,
    'other':        7
}

# mapping dyal currency l nombre
CURRENCY_MAP = {
    'us dollar':          0,
    'euro':               1,
    'bitcoin':            2,
    'yuan':               3,
    'ruble':              4,
    'rupee':              5,
    'uk pound':           6,
    'canadian dollar':    7,
    'australian dollar':  8,
    'swiss franc':        9,
    'yen':               10,
    'shekel':            11,
    'brazilian real':    12,
    'mexico peso':       13,
    'saudi riyal':       14,
}


def encode_payment_format(val):
    if pd.isna(val): return 7
    return PAYMENT_FORMAT_MAP.get(str(val).strip().lower(), 7)


def encode_currency(val):
    if pd.isna(val): return 0
    return CURRENCY_MAP.get(str(val).strip().lower(), 0)


def load_network(csv_path, verbose=True, max_normal=200000, random_seed=42):
    if verbose:
        print(f"\n[*] Chargement: {csv_path}")

    df = pd.read_csv(csv_path)
    if verbose:
        print(f"   -> {len(df)} transactions chargees.")

    df.columns = df.columns.str.strip()

    # --- Sampling ---
    fraud_df  = df[df['Is Laundering'] == 1]
    normal_df = df[df['Is Laundering'] == 0]

    if len(normal_df) > max_normal:
        normal_df = normal_df.sample(n=max_normal, random_state=random_seed)

    df = pd.concat([fraud_df, normal_df]).sample(
        frac=1, random_state=random_seed
    ).reset_index(drop=True)

    if verbose:
        print(f"   -> Sampling: {len(fraud_df)} fraud + {len(normal_df)} normal = {len(df)} total")

    # --- Renommage colonnes ---
    df = df.rename(columns={
        'Account':              'from_account',
        'Account.1':            'to_account',
        'From Bank':            'from_bank',
        'To Bank':              'to_bank',
        'Amount Paid':          'amount_paid',
        'Amount Received':      'amount_received',
        'Payment Currency':     'payment_currency',
        'Receiving Currency':   'receiving_currency',
        'Payment Format':       'payment_format',
        'Is Laundering':        'is_fraud',
        'Timestamp':            'timestamp'
    })

    # --- Mapping account → node_id ---
    acc_to_id   = {}
    id_to_acc   = {}
    acc_to_bank = {}
    counter     = 0

    for _, row in df.iterrows():
        src_key = f"{row['from_bank']}_{row['from_account']}"
        dst_key = f"{row['to_bank']}_{row['to_account']}"

        if src_key not in acc_to_id:
            acc_to_id[src_key]   = counter
            id_to_acc[counter]   = row['from_account']
            acc_to_bank[counter] = row['from_bank']
            counter += 1

        if dst_key not in acc_to_id:
            acc_to_id[dst_key]   = counter
            id_to_acc[counter]   = row['to_account']
            acc_to_bank[counter] = row['to_bank']
            counter += 1

    # --- Graph bach n7sbaw graph features ---
    G = nx.DiGraph()
    G.add_nodes_from(range(counter))

    for _, row in df.iterrows():
        src_key = f"{row['from_bank']}_{row['from_account']}"
        dst_key = f"{row['to_bank']}_{row['to_account']}"
        u = acc_to_id[src_key]
        v = acc_to_id[dst_key]
        w = float(row['amount_paid']) if pd.notna(row['amount_paid']) else 0.0

        if G.has_edge(u, v):
            G[u][v]['weight'] += w
            G[u][v]['count']  += 1
        else:
            G.add_edge(u, v, weight=w, count=1)

    # --- n7sbaw sender stats bach n3rfaw ila lmbalagh ghir l3ada ---
    sender_amounts = defaultdict(list)
    for _, row in df.iterrows():
        src_key = f"{row['from_bank']}_{row['from_account']}"
        w = float(row['amount_paid']) if pd.notna(row['amount_paid']) else 0.0
        sender_amounts[src_key].append(w)

    sender_mean = {}
    sender_std  = {}
    sender_count = {}
    for key, amounts in sender_amounts.items():
        sender_mean[key]  = np.mean(amounts)
        sender_std[key]   = np.std(amounts) if len(amounts) > 1 else 0.0
        sender_count[key] = len(amounts)

    # --- Transactions: kol wa7da b label sahi7 + features mubashira ---
    transactions = []

    for _, row in df.iterrows():
        src_key = f"{row['from_bank']}_{row['from_account']}"
        dst_key = f"{row['to_bank']}_{row['to_account']}"
        u = acc_to_id[src_key]
        v = acc_to_id[dst_key]

        amount_paid     = float(row['amount_paid'])     if pd.notna(row.get('amount_paid'))     else 0.0
        amount_received = float(row['amount_received']) if pd.notna(row.get('amount_received')) else 0.0

        # --- CSV features mubashira ---

        # same account (reinvestment flag)
        same_account = 1 if str(row['from_account']) == str(row['to_account']) else 0

        # same bank
        same_bank = 1 if str(row['from_bank']) == str(row['to_bank']) else 0

        # payment format encode
        pf_encoded = encode_payment_format(row.get('payment_format'))

        # currency encode
        pay_cur = encode_currency(row.get('payment_currency'))
        rec_cur = encode_currency(row.get('receiving_currency'))

        # currency match
        currency_match = 1 if pay_cur == rec_cur else 0

        # amount ratio (received / paid)
        amount_ratio = amount_received / (amount_paid + 1e-10)

        # amount deviation dyal sender (ila bda mbalagh ghir l3adato)
        s_mean = sender_mean.get(src_key, amount_paid)
        s_std  = sender_std.get(src_key, 1.0)
        if s_std == 0: s_std = 1.0
        sender_amount_zscore = abs(amount_paid - s_mean) / s_std

        # sender frequency (bzaf transactions = mshboh)
        sender_freq = sender_count.get(src_key, 1)

        # round amount flag
        round_flag = 1 if (amount_paid > 0 and amount_paid % 100 == 0) else 0

        # is reinvestment
        is_reinvestment = 1 if encode_payment_format(row.get('payment_format')) == 0 else 0

        ts_parts = parse_timestamp(row.get('timestamp', ''))

        transactions.append({
            'from':         src_key,
            'to':           dst_key,
            'from_node':    u,
            'to_node':      v,
            'from_account': str(row['from_account']),
            'to_account':   str(row['to_account']),
            'from_bank':    str(row['from_bank']),
            'to_bank':      str(row['to_bank']),
            # csv features mubashira
            'amount_paid':            amount_paid,
            'amount_received':        amount_received,
            'amount_ratio':           amount_ratio,
            'payment_format':         pf_encoded,
            'payment_currency':       pay_cur,
            'receiving_currency':     rec_cur,
            'currency_match':         currency_match,
            'same_account':           same_account,
            'same_bank':              same_bank,
            'sender_amount_zscore':   sender_amount_zscore,
            'sender_freq':            sender_freq,
            'round_amount_flag':      round_flag,
            'is_reinvestment':        is_reinvestment,
            # timestamp
            'is_fraud': int(row.get('is_fraud', 0)),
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