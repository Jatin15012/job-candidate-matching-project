import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

random.seed(42)
np.random.seed(42)

project_folder = Path(__file__).resolve().parent.parent
data_folder = project_folder / "data"
results_folder = project_folder / "results"
results_folder.mkdir(exist_ok=True)

feedback = pd.read_csv(data_folder / "feedback.csv")
texts = feedback["text"].tolist()
labels = (feedback["sentiment"] == "positive").astype(int).to_numpy()

all_indices = np.arange(len(texts))
train_indices, test_indices = train_test_split(
    all_indices,
    test_size=0.20,
    random_state=42,
    stratify=labels,
)

y_train = labels[train_indices]
y_test = labels[test_indices]
train_texts = [texts[i] for i in train_indices]
test_texts = [texts[i] for i in test_indices]

# Fit TF-IDF on training feedback only.
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
tfidf_train = tfidf.fit_transform(train_texts).toarray()
tfidf_test = tfidf.transform(test_texts).toarray()

# Train Word2Vec on training feedback only, then average the word vectors.
tokenized_train = [text.lower().split() for text in train_texts]
tokenized_all = [text.lower().split() for text in texts]

word_model = Word2Vec(
    sentences=tokenized_train,
    vector_size=50,
    window=3,
    min_count=1,
    workers=1,
    sg=0,
    seed=42,
    epochs=50,
)

def average_vectors(token_lists):
    rows = []
    for tokens in token_lists:
        vectors = [word_model.wv[word] for word in tokens if word in word_model.wv]
        if vectors:
            rows.append(np.mean(vectors, axis=0))
        else:
            rows.append(np.zeros(50))
    return np.array(rows)

all_word_vectors = average_vectors(tokenized_all)
word_train = all_word_vectors[train_indices]
word_test = all_word_vectors[test_indices]

def run_models(name, x_train, x_test):
    # Scale using training examples only.
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    results = {}

    # From-scratch linear SVM with hinge loss and L2 regularisation.
    signed_labels = np.where(y_train == 1, 1.0, -1.0)
    counts = np.bincount(y_train)
    class_weights = {
        0: len(y_train) / (2 * counts[0]),
        1: len(y_train) / (2 * counts[1]),
    }
    weights = np.array([class_weights[label] for label in y_train])

    w = np.zeros(x_train.shape[1])
    bias = 0.0
    learning_rate = 0.05
    regularization = 0.01
    rng = np.random.default_rng(42)
    start_time = time.time()

    for epoch in range(100):
        order = rng.permutation(len(y_train))
        for start in range(0, len(y_train), 32):
            indices = order[start:start + 32]
            xb = x_train[indices]
            yb = signed_labels[indices]
            wb = weights[indices]

            margins = yb * (xb @ w + bias)
            active = margins < 1

            grad_w = regularization * w
            grad_bias = 0.0
            if np.any(active):
                grad_w -= xb[active].T @ (wb[active] * yb[active]) / len(indices)
                grad_bias -= np.sum(wb[active] * yb[active]) / len(indices)

            w -= learning_rate * grad_w
            bias -= learning_rate * grad_bias

    svm_time = time.time() - start_time
    svm_predictions = ((x_test @ w + bias) >= 0).astype(int)

    results["scratch_svm"] = {
        "macro_f1": float(f1_score(y_test, svm_predictions, average="macro")),
        "confusion_matrix": confusion_matrix(y_test, svm_predictions).tolist(),
        "training_seconds": round(svm_time, 4),
    }

    # Small feed-forward neural network trained with backpropagation.
    network = MLPClassifier(
        hidden_layer_sizes=(16,),
        activation="relu",
        solver="adam",
        max_iter=500,
        random_state=42,
    )

    start_time = time.time()
    network.fit(x_train, y_train)
    network_time = time.time() - start_time
    network_predictions = network.predict(x_test)

    results["neural_network"] = {
        "macro_f1": float(f1_score(y_test, network_predictions, average="macro")),
        "confusion_matrix": confusion_matrix(y_test, network_predictions).tolist(),
        "training_seconds": round(network_time, 4),
    }

    return results

all_results = {
    "tfidf": run_models("tfidf", tfidf_train, tfidf_test),
    "word2vec_mean": run_models("word2vec", word_train, word_test),
}

(results_folder / "sentiment_results.json").write_text(
    json.dumps(all_results, indent=2)
)

print(json.dumps(all_results, indent=2))
print("Saved results/sentiment_results.json")