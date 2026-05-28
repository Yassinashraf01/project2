"""
Project 2: Data Classification Using AI
DecodeLabs Industrial Training Kit - Batch 2026

Pipeline (IPO Framework):
  INPUT   → Iris Dataset + Feature Scaling (StandardScaler)
  PROCESS → 80/20 Train-Test Split + KNN Algorithm (optimal K via Elbow Method)
  OUTPUT  → Accuracy, F1 Score, Confusion Matrix chart, Elbow Curve chart
"""

# ── IMPORTS ───────────────────────────────────────────────────────────────────
import numpy as np
import matplotlib
matplotlib.use("Agg")                   # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
)


# ── STEP 1: LOAD & UNDERSTAND THE DATASET ─────────────────────────────────────
def load_data():
    """Load the Iris benchmark dataset and print a summary."""
    iris = load_iris()
    X, y = iris.data, iris.target
    names = iris.target_names

    print("=" * 55)
    print("  Project 2: Data Classification Using AI")
    print("  DecodeLabs Industrial Training Kit 2026")
    print("=" * 55)
    print(f"\n📦 Dataset  : Iris Benchmark")
    print(f"   Samples  : {X.shape[0]}")
    print(f"   Features : {X.shape[1]}  {list(iris.feature_names)}")
    print(f"   Classes  : {len(names)}  {list(names)}")
    print(f"   Balance  : {dict(zip(names, np.bincount(y)))}\n")

    return X, y, names


# ── STEP 2: SPLIT (80 / 20) ───────────────────────────────────────────────────
def split_data(X, y):
    """
    Split into training (80%) and test (20%) sets.
    shuffle=True  → removes order bias
    stratify=y    → preserves class distribution in both sets
    random_state  → reproducible results
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True, stratify=y
    )
    print(f"✂️  Split → Train: {len(X_train)} | Test: {len(X_test)}\n")
    return X_train, X_test, y_train, y_test


# ── STEP 3: FEATURE SCALING (THE GATEKEEPER RULE) ────────────────────────────
def scale(X_train, X_test):
    """
    StandardScaler: mean=0, variance=1.
    KNN is distance-based — unscaled features bias results toward large-magnitude dims.
    CRITICAL: fit only on training data to prevent data leakage into the test set.
    """
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)   # fit + transform
    X_test_s  = scaler.transform(X_test)         # transform only
    print("⚖️  StandardScaler applied (mean=0, variance=1)\n")
    return X_train_s, X_test_s


# ── STEP 4: FIND OPTIMAL K (ELBOW METHOD) ────────────────────────────────────
def find_best_k(X_train, y_train, X_test, y_test, k_range=range(1, 21)):
    """
    Test every k in range and record the error rate.
    The elbow point (minimum error) gives the optimal k.
    """
    error_rates = []
    for k in k_range:
        m = KNeighborsClassifier(n_neighbors=k)
        m.fit(X_train, y_train)
        err = 1 - accuracy_score(y_test, m.predict(X_test))
        error_rates.append(err)

    best_k = list(k_range)[int(np.argmin(error_rates))]
    print(f"🔍 Optimal K = {best_k}  (error rate: {min(error_rates):.4f})\n")
    return best_k, error_rates, list(k_range)


# ── STEP 5: TRAIN & PREDICT ───────────────────────────────────────────────────
def train_and_predict(X_train, y_train, X_test, best_k):
    """
    Scikit-learn 3-step workflow:
      Instantiate → Fit → Predict
    """
    model = KNeighborsClassifier(n_neighbors=best_k)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return model, preds


# ── STEP 6: EVALUATE OUTPUT ───────────────────────────────────────────────────
def evaluate(y_test, preds, names):
    """Print accuracy, weighted F1, and full classification report."""
    acc = accuracy_score(y_test, preds)
    f1  = f1_score(y_test, preds, average="weighted")

    print("─" * 55)
    print("📊 OUTPUT VALIDATION")
    print("─" * 55)
    print(f"   Accuracy : {acc * 100:.2f}%")
    print(f"   F1 Score : {f1:.4f}  (weighted — handles class imbalance)")
    print()
    print(classification_report(y_test, preds, target_names=names))
    return acc, f1


# ── STEP 7: SAVE CONFUSION MATRIX ────────────────────────────────────────────
def save_confusion_matrix(y_test, preds, names):
    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=names, yticklabels=names, linewidths=0.5)
    plt.title("Confusion Matrix — KNN Iris Classifier\nDecodeLabs 2026", fontsize=13)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()
    print("   ✅ Saved → confusion_matrix.png")


# ── STEP 8: SAVE ELBOW CURVE ──────────────────────────────────────────────────
def save_elbow_curve(error_rates, k_range, best_k):
    plt.figure(figsize=(8, 4))
    plt.plot(k_range, error_rates, color="royalblue", linestyle="--",
             marker="o", markerfacecolor="red", markersize=7, linewidth=2)
    plt.axvline(x=best_k, color="orange", linestyle=":", linewidth=2,
                label=f"Optimal K = {best_k}")
    plt.title("Elbow Curve — Error Rate vs K\nDecodeLabs 2026", fontsize=13)
    plt.xlabel("K Value")
    plt.ylabel("Error Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig("elbow_curve.png", dpi=150)
    plt.close()
    print("   ✅ Saved → elbow_curve.png\n")


# ── MAIN ──────────────────────────────────────────────────────────────────────
def main():
    X, y, names = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_s, X_test_s = scale(X_train, X_test)
    best_k, error_rates, k_range = find_best_k(X_train_s, y_train, X_test_s, y_test)
    model, preds = train_and_predict(X_train_s, y_train, X_test_s, best_k)
    acc, f1 = evaluate(y_test, preds, names)

    print("📈 Saving charts...")
    save_confusion_matrix(y_test, preds, names)
    save_elbow_curve(error_rates, k_range, best_k)

    print("=" * 55)
    print("  ✅ Project 2 Complete!")
    print(f"  Accuracy : {acc * 100:.2f}%  |  F1 Score : {f1:.4f}")
    print("=" * 55)


if __name__ == "__main__":
    main()
