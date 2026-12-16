import json
from pathlib import Path

import pandas as pd
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer

project_folder = Path(__file__).resolve().parent.parent
data_folder = project_folder / "data"
results_folder = project_folder / "results"
results_folder.mkdir(exist_ok=True)

cvs = pd.read_csv(data_folder / "prepared_cvs.csv")
jobs = pd.read_csv(data_folder / "jobs.csv")

# Learn the word list and word importance from training CVs only.
training_cv_texts = cvs.loc[cvs["split"] == "train", "clean_text"]

vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
vectorizer.fit(training_cv_texts)

# Turn all CVs and jobs into number lists using that learned word list.
cv_vectors = vectorizer.transform(cvs["clean_text"])
job_vectors = vectorizer.transform(jobs["text"])

save_npz(results_folder / "cv_tfidf.npz", cv_vectors)
save_npz(results_folder / "job_tfidf.npz", job_vectors)

with open(results_folder / "tfidf_words.json", "w") as file:
    json.dump(vectorizer.get_feature_names_out().tolist(), file, indent=2)

print("CV number-list shape:", cv_vectors.shape)
print("Job number-list shape:", job_vectors.shape)
print("Saved TF-IDF files in results/")