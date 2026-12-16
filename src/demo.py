from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression

project_folder = Path(__file__).resolve().parent.parent
pairs = pd.read_csv(project_folder / "data" / "shortlist_pairs.csv")
jobs = pd.read_csv(project_folder / "data" / "jobs.csv")

features = ["tfidf_cosine", "cbow_cosine", "skill_score"]
train = pairs[pairs["split"] == "train"].dropna(subset=features)

model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42,
)
model.fit(train[features], train["label"])

print("Available jobs:")
print(jobs[["job_id", "family"]].to_string(index=False))
job_id = input("Enter a job_id: ").strip()

selected = pairs[pairs["job_id"].astype(str) == job_id].copy()
if selected.empty:
    raise SystemExit("That job_id was not found.")

selected["match_probability"] = model.predict_proba(selected[features])[:, 1]
top10 = selected.sort_values("match_probability", ascending=False).head(10)

print(f"\nTop candidates for {job_id}:")
print(
    top10[
        ["candidate_id", "tfidf_cosine", "cbow_cosine",
         "skill_score", "match_probability"]
    ].to_string(index=False, float_format=lambda value: f"{value:.3f}")
)