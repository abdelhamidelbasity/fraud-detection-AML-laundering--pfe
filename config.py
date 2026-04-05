"""
CONFIGURATION GÉNÉRALE - Fraud Detection System
Kolchi mn hna - ila bghiti tbdel chi haja, hna kathdar
"""

# 1. PATHFINDER - Bach ndozo 3la les flux suspects
PATHFINDER = {
    'beam_width': 3000,          # Mnasat l i3 11th + 12GB RAM
    'min_path_length': 3,
    'max_path_length': 5,
    'heavy_threshold': 0.99
}

# 2. NETEMD - Analyse des déviations
NETEMD = {
    'reference_networks': 15,
    'null_networks': 5
}

# 3. LOCALISATION - Spectral Analysis
LOCALISATION = {
    'n_eigenvectors': 5,         # 5 kafi o khfif f memory
    'fast_mode': True
}

# 4. DETECTOR
DETECTOR = {
    'verbose': True,
    'random_seed': 42
}

# 5. ML
ML_PARAMS = {
    'test_size': 0.2,
    'n_estimators': 200,
    'max_depth': 10,
    'threshold': 0.45
}

print("Configuration chargée.")