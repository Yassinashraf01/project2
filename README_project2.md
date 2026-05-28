# Project 2 — Data Classification Using AI 🤖
**DecodeLabs Industrial Training Kit | Batch 2026**

## Goal
Build a KNN classification model on the Iris dataset, evaluate it with a confusion matrix and F1 score.

## Pipeline (IPO Framework)
```
INPUT           PROCESS                   OUTPUT
─────────────   ───────────────────────   ──────────────────────
Iris Dataset  → StandardScaler          → Accuracy Score
150 samples     80/20 Train-Test Split    F1 Score (weighted)
4 features      KNN (optimal K via        confusion_matrix.png
3 classes       Elbow Method)             elbow_curve.png
```

## Install & Run
```bash
pip install -r requirements.txt
python classifier.py
```

## Key Concepts
| Concept | Why It Matters |
|---|---|
| StandardScaler | KNN is distance-based — raw magnitudes bias results |
| 80/20 Split + Shuffle | Removes order bias, prevents overfitting |
| Elbow Method | Finds optimal K (min error rate) programmatically |
| F1 Score | More reliable than accuracy on class-balanced data |
| Confusion Matrix | Shows TP / FP / FN / TN per class visually |

## Expected Results
- **Accuracy:** ~96–100%
- **F1 Score:** ~0.96+
- **Output files:** `confusion_matrix.png`, `elbow_curve.png`
