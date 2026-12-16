from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity

project_folder = Path(__file__).resolve().parent.parent
data_folder = project_folder / "data"
results_folder = project_folder / "results"

sys.path.insert(0, str(project_folder / "src"))
from skill_matching import edit_similarity, character_jaccard

cvs = pd.read_csv(data_folder / "prepared_cvs.csv")
jobs = pd.read_csv(data_folder / "jobs.csv")

# Load the TF-IDF and CBOW number lists we already made.
cv_tfidf = load_npz(results_folder / "cv_tfidf.npz")
job_tfidf = load_npz(results_folder / "job_tfidf.npz")
tfidf_scores = cosine_similarity(job_tfidf, cv_tfidf)

cbow = np.load(results_folder / "cbow_word2vec.npz")["weighted_mean"]
number_of_cvs = len(cvs)
cbow_scores = cosine_similarity(
    cbow[number_of_cvs:], cbow[:number_of_cvs]
)

rows = []

for job_index, job in jobs.iterrows():
    required_skills = job["skills"].split(", ")

    for cv_index, cv in cvs.iterrows():
        candidate_skills = cv["skills"].split(", ")
        per_skill_scores = []

        for required in required_skills:
            best = max(
                (
                    edit_similarity(candidate_skill, required)
                    + character_jaccard(candidate_skill, required)
                ) / 2
                for candidate_skill in candidate_skills
            )
            per_skill_scores.append(best)

        rows.append({
            "candidate_id": cv["candidate_id"],
            "job_id": job["job_id"],
            "split": cv["split"],
            "label": int(cv["family"] == job["family"]),
            "tfidf_cosine": tfidf_scores[job_index, cv_index],
            "cbow_cosine": cbow_scores[job_index, cv_index],
            "skill_score": float(np.mean(per_skill_scores)),
        })

pairs = pd.DataFrame(rows)
pairs.to_csv(data_folder / "shortlist_pairs.csv", index=False)

print("Created", len(pairs), "candidate-job pairs.")
print("Pairs by split and label:")
print(pd.crosstab(pairs["split"], pairs["label"]))
print("Saved data/shortlist_pairs.csv")