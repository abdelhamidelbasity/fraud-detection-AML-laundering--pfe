# Financial Fraud Detection System (PFE)

## 📌 Overview
This project is an advanced **Transaction-Level Fraud Detection System** developed as an End-of-Studies Project (PFE). It focuses on identifying suspicious flows and anomalies in large-scale financial transaction networks.

By taking transaction datasets as input, the system reconstructs the transaction graph, computes complex network-based features, and utilizes a Machine Learning pipeline to classify whether a transaction is likely fraudulent or normal.

## 🚀 Key Features
- **Extensive Feature Extraction**: Automatically extracts both basic transaction details and complex graph features.
- **Pathfinder Algorithm**: Traces suspicious transaction flows between accounts.
- **NetEMD & Spectral Localization**: Analyzes network deviations against reference distributions for pinpointing anomalies.
- **Automated ML Pipeline**: Evaluates multiple machine learning algorithms including Random Forest, XGBoost, and Stacking Ensembles to effectively classify imbalanced network data.

## 📊 ML Models & Evaluation
During the experimental phase of this project, several algorithms were trained and evaluated on the generated graph features:
- **Random Forest** 
- **XGBoost**
- **Stacking Ensemble Models** (Gradient Boosting)

**🏆 Best Model: Stacking Ensemble**
The Stacking model delivered the most balanced and optimal results without suffering from overfitting. 
- **Accuracy**: 0.96
- **Precision**: 0.81
- **Recall**: 0.84
- **Overfitting Avoided**: The Train/Test scores were extremely close, meaning the model perfectly learned the data schemas.
- **AUC-ROC & AUC-PR**: Showing high robustness in treating new data securely and accurately.

## ⚙️ How it Works
1. Place your dataset (e.g., `HI-Small_Trans.csv`) in the base directory.
2. The `main.py` entry point orchestrates the workflow.
3. Check `config.py` to modify parameters like maximum path lengths, memory limits, and the ML model configurations.
4. Outputs will be saved as fully processed features ready for further training or analysis.

## 🛠 Usage
Run the pipeline to generate graph features and a final dataset:
```bash
python main.py [input_dataset.csv] [output_dataset.csv]
```

Example:
```bash
python main.py HI-Small_Trans.csv final_edge_dataset.csv
```

## 📂 Project Structure
- `main.py`: The core process runner.
- `config.py`: Centralized configuration.
- `detector.py`, `data_loader.py`, `feature_extractor.py`: Handle data processing.
- `pathfinder.py`, `netemd.py`, `localisation.py`: Network and graph analytical algorithms.
- `trainer.py`: Evaluator and model trainer.

---
*Created as part of an End-of-Studies Project (PFE).*
