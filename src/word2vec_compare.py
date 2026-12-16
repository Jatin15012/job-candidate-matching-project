import re
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer

project_folder = Path(__file__).resolve().parent.parent
data_folder = project_folder / "data"
results_folder = project_folder / "results"
results_folder.mkdir(exist_ok=True)

cvs = pd.read_csv(data_folder / "prepared_cvs.csv")
jobs = pd.read_csv(data_folder / "jobs.csv")

def clean(text):
    return re.findall(r"[a-z0-9+#.]+", text.lower())

# Train only on training CVs.
train_texts = cvs.loc[cvs["split"] == "train", "clean_text"].tolist()
training_sentences = [clean(text) for text in train_texts]

all_texts = cvs["clean_text"].tolist() + jobs["text"].tolist()
all_tokens = [clean(text) for text in all_texts]

# Learn word importance from training CVs for the weighted-average vectors.
tfidf = TfidfVectorizer(
    tokenizer=str.split,
    preprocessor=None,
    token_pattern=None,
    lowercase=False,
)
tfidf.fit(train_texts)
idf = dict(zip(tfidf.get_feature_names_out(), tfidf.idf_))

settings = []

for model_name, skip_gram in [("cbow", 0), ("skipgram", 1)]:
    for dimensions in [50, 100]:
        for window_size in [2, 5]:
            model = Word2Vec(
                sentences=training_sentences,
                vector_size=dimensions,
                window=window_size,
                min_count=1,
                workers=1,
                sg=skip_gram,
                seed=42,
                epochs=30,
            )

            mean_vectors = []
            weighted_vectors = []

            for tokens in all_tokens:
                known_words = [word for word in tokens if word in model.wv]

                if known_words:
                    vectors = np.array([model.wv[word] for word in known_words])
                    mean_vectors.append(vectors.mean(axis=0))

                    weights = np.array([idf.get(word, 1.0) for word in known_words])
                    weighted_vectors.append(
                        np.average(vectors, axis=0, weights=weights)
                    )
                else:
                    mean_vectors.append(np.zeros(dimensions))
                    weighted_vectors.append(np.zeros(dimensions))

            mean_vectors = np.array(mean_vectors)
            weighted_vectors = np.array(weighted_vectors)

            filename = f"{model_name}_d{dimensions}_w{window_size}.npz"
            np.savez(
                results_folder / filename,
                mean=mean_vectors,
                weighted_mean=weighted_vectors,
            )

            settings.append({
                "model": model_name,
                "dimensions": dimensions,
                "window": window_size,
                "mean_file": filename,
            })

            print(
                model_name,
                "dimensions:", dimensions,
                "window:", window_size,
                "shape:", mean_vectors.shape,
            )

            # Keep one 50-dimensional model available to the ranking script.
            if dimensions == 50 and window_size == 2:
                np.savez(
                    results_folder / f"{model_name}_word2vec.npz",
                    mean=mean_vectors,
                    weighted_mean=weighted_vectors,
                )

            if "python" in model.wv and dimensions == 50 and window_size == 2:
                print("Words near python:", model.wv.most_similar("python", topn=5))

pd.DataFrame(settings).to_csv(
    results_folder / "word2vec_settings.csv",
    index=False,
)
print("Saved Word2Vec vectors and settings in results/")