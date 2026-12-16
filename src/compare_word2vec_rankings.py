from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

project_folder = Path(__file__).resolve().parent.parent
data_folder = project_folder / "data"
results_folder = project_folder / "results"

cvs = pd.read_csv(data_folder / "prepared_cvs.csv")
jobs = pd.read_csv(data_folder / "jobs.csv")
number_of_cvs = len(cvs)

def ranking_metrics(relevance, k=10):
    top = relevance[:k]
    total_relevant = max(1, int(relevance.sum()))

    precision_at_k = float(top.mean())
    recall_at_k = float(top.sum() / total_relevant)

    hits = 0
    precision_sum = 0.0
    reciprocal_rank = 0.0

    for rank, is_relevant in enumerate(relevance, start=1):
        if is_relevant:
            hits += 1
            precision_sum += hits / rank
            if reciprocal_rank == 0:
                reciprocal_rank = 1 / rank

    average_precision = precision_sum / total_relevant

    discounts = 1 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(top * discounts))
    ideal_count = min(k, total_relevant)
    ideal_dcg = float(np.sum(discounts[:ideal_count]))
    ndcg_at_k = dcg / ideal_dcg if ideal_dcg else 0.0

    return precision_at_k, recall_at_k, average_precision, ndcg_at_k, reciprocal_rank

rows = []

# Compare every trained model using both pooling methods.
for model_name in ["cbow", "skipgram"]:
    for dimensions in [50, 100]:
        for window_size in [2, 5]:
            filename = (
                results_folder
                / f"{model_name}_d{dimensions}_w{window_size}.npz"
            )
            saved = np.load(filename)

            for pooling in ["mean", "weighted_mean"]:
                vectors = saved[pooling]
                job_vectors = vectors[number_of_cvs:]
                cv_vectors = vectors[:number_of_cvs]
                scores = cosine_similarity(job_vectors, cv_vectors)

                job_results = []

                for job_index, job in jobs.iterrows():
                    order = np.argsort(-scores[job_index])
                    relevance = (
                        cvs["family"].to_numpy()[order] == job["family"]
                    ).astype(int)

                    job_results.append(
                        ranking_metrics(relevance)
                    )

                averages = np.array(job_results).mean(axis=0)

                rows.append({
                    "model": model_name,
                    "dimensions": dimensions,
                    "window": window_size,
                    "pooling": pooling,
                    "P@10": averages[0],
                    "Recall@10": averages[1],
                    "MAP": averages[2],
                    "NDCG@10": averages[3],
                    "MRR": averages[4],
                })

comparison = pd.DataFrame(rows)
comparison.to_csv(
    results_folder / "word2vec_ranking_comparison.csv",
    index=False,
)

print(comparison.round(3).to_string(index=False))
print()
print("Saved results/word2vec_ranking_comparison.csv")