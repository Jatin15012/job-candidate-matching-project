from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

project_folder = Path(__file__).resolve().parent.parent
pairs = pd.read_csv(project_folder / "data" / "shortlist_pairs.csv")
results_folder = project_folder / "results"

features = ["tfidf_cosine", "cbow_cosine", "skill_score"]
train = pairs[pairs["split"] == "train"]
validation = pairs[pairs["split"] == "validation"]

scaler = StandardScaler()
x_train = scaler.fit_transform(train[features])
x_validation = scaler.transform(validation[features])
y_train = train["label"].to_numpy()
y_validation = validation["label"].to_numpy()

counts = np.bincount(y_train)
class_weights = {
    0: len(y_train) / (2 * counts[0]),
    1: len(y_train) / (2 * counts[1]),
}
sample_weights = np.array([class_weights[label] for label in y_train])

def train_svm(x, y, weights, learning_rate, regularization, penalty):
    signed_y = np.where(y == 1, 1.0, -1.0)
    w = np.zeros(x.shape[1])
    b = 0.0
    rng = np.random.default_rng(42)
    epochs = 80
    batch_size = 32

    for epoch in range(epochs):
        order = rng.permutation(len(y))

        for start in range(0, len(y), batch_size):
            indices = order[start:start + batch_size]
            xb = x[indices]
            yb = signed_y[indices]
            wb = weights[indices]

            margins = yb * (xb @ w + b)
            active = margins < 1

            if penalty == "L2":
                grad_w = regularization * w
            else:
                # The sign is a subgradient of the L1 penalty.
                grad_w = regularization * np.sign(w)

            grad_b = 0.0

            if np.any(active):
                grad_w -= xb[active].T @ (wb[active] * yb[active]) / len(indices)
                grad_b -= np.sum(wb[active] * yb[active]) / len(indices)

            w -= learning_rate * grad_w
            b -= learning_rate * grad_b

    predictions = ((x @ w + b) >= 0).astype(int)

    margins = signed_y * (x @ w + b)
    hinge = np.maximum(0, 1 - margins)
    if penalty == "L2":
        penalty_loss = regularization * np.sum(w ** 2) / 2
    else:
        penalty_loss = regularization * np.sum(np.abs(w))

    final_loss = penalty_loss + np.average(hinge, weights=weights)
    return w, b, float(final_loss)

rows = []

for penalty in ["L1", "L2"]:
    for learning_rate in [0.001, 0.05, 5.0]:
        for regularization in [0.0, 0.01, 1.0]:
            start_time = time.time()

            w, bias, loss = train_svm(
                x_train,
                y_train,
                sample_weights,
                learning_rate,
                regularization,
                penalty,
            )
            predictions = ((x_validation @ w + bias) >= 0).astype(int)

            seconds = time.time() - start_time

            rows.append({
                "penalty": penalty,
                "learning_rate": learning_rate,
                "lambda": regularization,
                "validation_accuracy": accuracy_score(
                    y_validation, predictions
                ),
                "validation_macro_f1": f1_score(
                    y_validation, predictions, average="macro"
                ),
                "final_training_loss": loss,
                "training_seconds": round(seconds, 4),
            })

results = pd.DataFrame(rows)
results.to_csv(
    results_folder / "svm_experiments.csv",
    index=False,
)

print(results.round(3).to_string(index=False))
print()
print("Saved results/svm_experiments.csv")