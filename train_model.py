"""
MalGuard AI - Model Training Pipeline
Trains a Random Forest classifier on the EMBER-style feature set.
Run this script before starting the backend server.

Usage:
    python train_model.py                    # uses synthetic demo data
    python train_model.py --data dataset.csv # uses your real CSV dataset
"""

import os
import argparse
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, roc_auc_score, roc_curve)
from sklearn.preprocessing import StandardScaler

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR   = os.path.join(BASE_DIR, "model")
GRAPHS_DIR  = os.path.join(BASE_DIR, "static", "graphs")
MODEL_PATH  = os.path.join(MODEL_DIR, "malguard_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(GRAPHS_DIR, exist_ok=True)

FEATURE_NAMES = [
    "byte_entropy",   # Shannon entropy of file bytes (0-8)
    "pe_imports",     # Number of imported functions
    "file_size",      # File size in bytes
    "section_count",  # Number of PE sections
    "api_calls",      # Suspicious API call count
    "string_count",   # Printable ASCII string count
    "header_flags",   # 1 if valid MZ/PE header present
]

# ── Synthetic dataset generator (for demo / testing) ────────────────────
def generate_synthetic_data(n_samples: int = 5000, random_state: int = 42):
    """
    Generate realistic synthetic malware/benign feature distributions.
    Replace this with your real dataset (EMBER / Kaggle) for production.
    """
    rng = np.random.RandomState(random_state)
    n_safe    = n_samples // 2
    n_malware = n_samples - n_safe

    # Benign files: lower entropy, moderate imports, variable size
    safe = np.column_stack([
        rng.normal(5.2, 0.8, n_safe),          # byte_entropy
        rng.randint(5,  150, n_safe),           # pe_imports
        rng.randint(10_000, 5_000_000, n_safe), # file_size
        rng.randint(1, 8, n_safe),              # section_count
        rng.randint(0, 3, n_safe),              # api_calls
        rng.randint(100, 5000, n_safe),         # string_count
        rng.choice([0, 1], n_safe, p=[0.2, 0.8]),  # header_flags
    ])

    # Malware: higher entropy (packed), more suspicious APIs
    malware = np.column_stack([
        rng.normal(7.1, 0.5, n_malware),           # byte_entropy
        rng.randint(50, 300, n_malware),            # pe_imports
        rng.randint(50_000, 2_000_000, n_malware),  # file_size
        rng.randint(3, 15, n_malware),              # section_count
        rng.randint(4, 8, n_malware),               # api_calls
        rng.randint(50, 2000, n_malware),           # string_count
        rng.choice([0, 1], n_malware, p=[0.1, 0.9]),  # header_flags
    ])

    X = np.vstack([safe, malware])
    y = np.array([0] * n_safe + [1] * n_malware)

    # Shuffle
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


def load_csv_dataset(path: str):
    """Load real dataset from CSV. Expects feature columns + 'label' column."""
    df = pd.read_csv(path)
    df = df.dropna()
    if "label" not in df.columns:
        raise ValueError("CSV must contain a 'label' column (0=safe, 1=malware).")
    # Use FEATURE_NAMES columns if present, else use all non-label columns
    available = [c for c in FEATURE_NAMES if c in df.columns]
    feature_cols = available if available else [c for c in df.columns if c != "label"]
    X = df[feature_cols].values
    y = df["label"].values
    print(f"[Data] Loaded {len(y)} samples, {len(feature_cols)} features from {path}")
    return X, y


# ── Plotting helpers ──────────────────────────────────────────────────────
def plot_confusion_matrix(cm, path):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                xticklabels=['Safe', 'Malware'],
                yticklabels=['Safe', 'Malware'], ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Plot] Confusion matrix saved -> {path}")


def plot_roc_curve(y_test, y_proba, path):
    fpr, tpr, _ = roc_curve(y_test, y_proba[:, 1])
    auc = roc_auc_score(y_test, y_proba[:, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color='#1D9E75', lw=2, label=f'AUC = {auc:.3f}')
    ax.plot([0, 1], [0, 1], 'k--', lw=1)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve')
    ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Plot] ROC curve saved -> {path}")


def plot_feature_importance(model, feature_names, path):
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = ['#1D9E75' if i == indices[0] else '#9FE1CB' for i in range(len(importances))]
    ax.barh([feature_names[i] for i in indices[::-1]],
            importances[indices[::-1]], color=colors[::-1])
    ax.set_xlabel('Importance Score')
    ax.set_title('Feature Importance')
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Plot] Feature importance saved -> {path}")


def plot_accuracy_bar(report_dict, path):
    metrics = ['precision', 'recall', 'f1-score']
    malware_scores = [report_dict['1'][m] for m in metrics]
    safe_scores    = [report_dict['0'][m] for m in metrics]
    x = np.arange(len(metrics))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - width/2, safe_scores,    width, label='Safe',    color='#1D9E75')
    ax.bar(x + width/2, malware_scores, width, label='Malware', color='#E24B4A')
    ax.set_xticks(x)
    ax.set_xticklabels([m.capitalize() for m in metrics])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Score')
    ax.set_title('Per-Class Metrics')
    ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Plot] Accuracy bar saved -> {path}")


# ── Main training pipeline ────────────────────────────────────────────────
def train(data_path: str = None):
    print("\n+------------------------------+")
    print("|   MalGuard AI - Training     |")
    print("+------------------------------+\n")

    # 1. Load data
    if data_path:
        X, y = load_csv_dataset(data_path)
    else:
        print("[Data] No CSV provided — generating synthetic demo dataset (5000 samples)")
        X, y = generate_synthetic_data(n_samples=5000)

    print(f"[Data] Total samples : {len(y)}")
    print(f"[Data] Safe          : {(y==0).sum()}")
    print(f"[Data] Malware       : {(y==1).sum()}\n")

    # 2. Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    # 3. Scale (optional for RF, useful if you switch to SVM/NN)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
    joblib.dump(scaler, SCALER_PATH)
    print(f"[Scaler] Saved -> {SCALER_PATH}")

    # 4. Train Random Forest
    print("[Train] Fitting RandomForestClassifier …")
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    clf.fit(X_train_s, y_train)

    # 5. Cross-validation
    cv_scores = cross_val_score(clf, X_train_s, y_train, cv=5, scoring='f1')
    print(f"[CV]    5-Fold F1: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # 6. Evaluate on test set
    y_pred  = clf.predict(X_test_s)
    y_proba = clf.predict_proba(X_test_s)
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba[:, 1])

    print(f"\n[Results] Accuracy : {acc*100:.2f}%")
    print(f"[Results] ROC-AUC  : {auc:.4f}")
    print("\n[Classification Report]")
    report = classification_report(y_test, y_pred, target_names=['Safe', 'Malware'])
    print(report)
    report_dict = classification_report(y_test, y_pred, output_dict=True)

    # 7. Save model
    joblib.dump(clf, MODEL_PATH)
    print(f"[Model] Saved -> {MODEL_PATH}")

    # 8. Generate plots
    cm = confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm,       os.path.join(GRAPHS_DIR, "confusion_matrix.png"))
    plot_roc_curve(y_test, y_proba, os.path.join(GRAPHS_DIR, "roc_curve.png"))
    plot_feature_importance(clf, FEATURE_NAMES, os.path.join(GRAPHS_DIR, "feature_importance.png"))
    plot_accuracy_bar(report_dict,  os.path.join(GRAPHS_DIR, "accuracy_bar.png"))

    print("\n[Done] Training complete. Start the server with: python app.py\n")
    return clf


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='MalGuard AI — Model Trainer')
    parser.add_argument('--data', type=str, default=None,
                        help='Path to CSV dataset (optional)')
    args = parser.parse_args()
    train(data_path=args.data)
