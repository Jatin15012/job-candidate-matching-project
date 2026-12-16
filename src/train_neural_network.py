import json
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

project_folder = Path(__file__).resolve().parent.parent
pairs = pd.read_csv(project_folder / "data" / "shortlist_pairs.csv")
results_folder = project_folder / "results"
results_folder.mkdir(exist_ok=True)

features = ["tfidf_cosine", "cbow_cosine", "skill_score"]
train = pairs[pairs["split"] == "train"]
test = pairs[pairs["split"] == "test"]

# Learn the scaling from training pairs only.
scaler = StandardScaler()
x_train = scaler.fit_transform(train[features])
x_test = scaler.transform(test[features])
y_train = train["label"]
y_test = test["label"]

network = MLPClassifier(
    hidden_layer_sizes=(16,),
    activation="relu",
    solver="adam",
    max_iter=500,
    random_state=42,
)

start_time = time.time()
network.fit(x_train, y_train)
training_seconds = time.time() - start_time

predictions = network.predict(x_test)

results = {
    "accuracy": float(accuracy_score(y_test, predictions)),
    "macro_f1": float(f1_score(y_test, predictions, average="macro")),
    "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    "training_seconds": round(training_seconds, 4),
    "hidden_layers": [16],
    "activation": "relu",
}

(results_folder / "neural_network_results.json").write_text(
    json.dumps(results, indent=2)
)

pd.DataFrame({
    "epoch": range(1, len(network.loss_curve_) + 1),
    "training_loss": network.loss_curve_,
}).to_csv(results_folder / "neural_network_loss_curve.csv", index=False)

print(json.dumps(results, indent=2))
print("Saved neural network results and loss curve.")