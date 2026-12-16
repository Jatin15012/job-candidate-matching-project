import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

project_folder = Path(__file__).resolve().parent.parent
pairs = pd.read_csv(project_folder / "data" / "shortlist_pairs.csv")
results_folder = project_folder / "results"
results_folder.mkdir(exist_ok=True)

feature_names = ["tfidf_cosine", "cbow_cosine", "skill_score"]
train = pairs[pairs["split"] == "train"]
test = pairs[pairs["split"] == "test"]

# Scale using training data only.
scaler = StandardScaler()
x_train = scaler.fit_transform(train[feature_names])
x_test = scaler.transform(test[feature_names])
y_train = train["label"].to_numpy()
y_test = test["label"].to_numpy()

# Give positive and negative examples equal total influence.
counts = np.bincount(y_train)
class_weights = {
    0: len(y_train) / (2 * counts[0]),
    1: len(y_train) / (2 * counts[1]),
}
sample_weights = np.array([class_weights[label] for label in y_train])

def train_svm_from_scratch(x, y, weights, learning_rate=0.05,
                           regularization=0.01, epochs=100, batch_size=32):
    # SVM loss: regularization * ||w||² / 2
    #          + weighted mean(max(0, 1 - y * (Xw + b)))
    # Labels are changed from 0/1 to -1/+1 for the hinge-loss formula.
    y_signed = np.where(y == 1, 1.0, -1.0)
    w = np.zeros(x.shape[1])
    b = 0.0
    rng = np.random.default_rng(42)
    losses = []

    for epoch in range(epochs):
        order = rng.permutation(len(y))
        for start in range(0, len(y), batch_size):
            indices = order[start:start + batch_size]
            xb = x[indices]
            yb = y_signed[indices]
            wb = weights[indices]

            margins = yb * (xb @ w + b)
            active = margins < 1

            grad_w = regularization * w
            grad_b = 0.0

            if np.any(active):
                active_weights = wb[active]
                grad_w -= xb[active].T @ (active_weights * yb[active]) / len(indices)
                grad_b -= np.sum(active_weights * yb[active]) / len(indices)

            w -= learning_rate * grad_w
            b -= learning_rate * grad_b

        margins = y_signed * (x @ w + b)
        hinge = np.maximum(0, 1 - margins)
        loss = (
            regularization * (w @ w) / 2
            + np.average(hinge, weights=weights)
        )
        losses.append(float(loss))

    return w, b, losses

start_time = time.time()
weights, bias, losses = train_svm_from_scratch(
    x_train, y_train, sample_weights
)
scratch_time = time.time() - start_time

scratch_predictions = ((x_test @ weights + bias) >= 0).astype(int)

library_model = LinearSVC(class_weight="balanced", random_state=42)
start_time = time.time()
library_model.fit(x_train, y_train)
library_time = time.time() - start_time
library_predictions = library_model.predict(x_test)

def summarize(name, predictions, elapsed):
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro")),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "training_seconds": round(elapsed, 4),
    }

results = {
    "scratch_svm": summarize(
        "From-scratch SVM", scratch_predictions, scratch_time
    ),
    "linear_svc": summarize(
        "LinearSVC", library_predictions, library_time
    ),
}

(results_folder / "svm_results.json").write_text(
    json.dumps(results, indent=2)
)
pd.DataFrame({"epoch": range(1, len(losses) + 1), "loss": losses}).to_csv(
    results_folder / "svm_loss_curve.csv",
    index=False,
)

print(json.dumps(results, indent=2))
print("Saved SVM results and loss curve.")