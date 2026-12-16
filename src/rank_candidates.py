from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity

project_folder = Path(__file__).resolve().parent.parent
data_folder = project_folder / "data"
results_folder = project_folder / "results"
results_folder.mkdir(exist_ok=True)

sys.path.insert(0, str(project_folder / "src"))
from skill_matching import edit_similarity, character_jaccard

cvs = pd.read_csv(data_folder / "prepared_cvs.csv")
jobs = pd.read_csv(data_folder / "jobs.csv")
number_of_cvs = len(cvs)

# Calculate text similarity using TF-IDF.
cv_tfidf = load_npz(results_folder / "cv_tfidf.npz")
job_tfidf = load_npz(results_folder / "job_tfidf.npz")
tfidf_scores = cosine_similarity(job_tfidf, cv_tfidf)

# Load the Word2Vec document vectors created earlier.
cbow_vectors = np.load(results_folder / "cbow_word2vec.npz")["mean"]
skipgram_vectors = np.load(results_folder / "skipgram_word2vec.npz")["mean"]

cbow_scores = cosine_similarity(
    cbow_vectors[number_of_cvs:], cbow_vectors[:number_of_cvs]
)
skipgram_scores = cosine_similarity(
    skipgram_vectors[number_of_cvs:], skipgram_vectors[:number_of_cvs]
)

# Give each required job skill the best match found in a candidate's CV.
skill_scores = np.zeros((len(jobs), number_of_cvs))

for job_index, job in jobs.iterrows():
    required_skills = job["skills"].split(", ")

    for cv_index, cv in cvs.iterrows():
        candidate_skills = cv["skills"].split(", ")
        per_skill_scores = []

        for required in required_skills:
            best_match = max(
                (
                    edit_similarity(candidate_skill, required)
                    + character_jaccard(candidate_skill, required)
                ) / 2
                for candidate_skill in candidate_skills
            )
            per_skill_scores.append(best_match)

        skill_scores[job_index, cv_index] = np.mean(per_skill_scores)

# Combine text and skills: 60% text similarity + 40% skill similarity.
rankings = {
    "tfidf_only": tfidf_scores,
    "cbow_only": cbow_scores,
    "skipgram_only": skipgram_scores,
    "cbow_plus_skills": 0.6 * cbow_scores + 0.4 * skill_scores,
    "skipgram_plus_skills": 0.6 * skipgram_scores + 0.4 * skill_scores,
}

def measure_ranking(relevance):
    k = 10
    top_k = relevance[:k]
    total_relevant = max(1, int(relevance.sum()))

    precision_at_10 = top_k.mean()
    recall_at_10 = top_k.sum() / total_relevant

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
    dcg = np.sum(top_k * discounts)
    ideal_relevance = np.ones(min(k, total_relevant))
    ideal_dcg = np.sum(ideal_relevance * discounts[:len(ideal_relevance)])
    ndcg_at_10 = dcg / ideal_dcg if ideal_dcg else 0.0

    return precision_at_10, recall_at_10, average_precision, ndcg_at_10, reciprocal_rank

metric_rows = []
top_rows = []

for method, scores_by_job in rankings.items():
    for job_index, job in jobs.iterrows():
        order = np.argsort(-scores_by_job[job_index])
        relevant = (cvs["family"].to_numpy()[order] == job["family"]).astype(int)

        p10, r10, ap, ndcg10, mrr = measure_ranking(relevant)
        metric_rows.append({
            "method": method,
            "job_id": job["job_id"],
            "P@10": p10,
            "Recall@10": r10,
            "AP": ap,
            "NDCG@10": ndcg10,
            "MRR": mrr,
        })

        for rank, cv_index in enumerate(order[:10], start=1):
            top_rows.append({
                "method": method,
                "job_id": job["job_id"],
                "rank": rank,
                "candidate_id": cvs.iloc[cv_index]["candidate_id"],
                "candidate_family": cvs.iloc[cv_index]["family"],
                "proxy_relevant": int(cvs.iloc[cv_index]["family"] == job["family"]),
                "final_score": scores_by_job[job_index, cv_index],
            })

metrics = pd.DataFrame(metric_rows)
metrics.to_csv(results_folder / "ranking_metrics.csv", index=False)
pd.DataFrame(top_rows).to_csv(results_folder / "top10_rankings.csv", index=False)

print("Average ranking scores by method:")
print(metrics.groupby("method")[["P@10", "Recall@10", "AP", "NDCG@10", "MRR"]].mean().round(3))
print()
print("Saved ranking_metrics.csv and top10_rankings.csv in results/")