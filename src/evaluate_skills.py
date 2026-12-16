import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score

project_folder = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_folder / "src"))

from skill_matching import edit_similarity, character_jaccard

pairs_file = project_folder / "results" / "skill_pairs_to_label.csv"
pairs = pd.read_csv(pairs_file)

# "yes" means the human said these skills match.
gold = pairs["gold_match"].str.strip().str.lower() == "yes"

# For this first check, scores of 0.8 or higher count as a predicted match.
threshold = 0.8

for name, similarity_function in [
    ("Edit similarity", edit_similarity),
    ("Character Jaccard", character_jaccard),
]:
    scores = pairs.apply(
        lambda row: similarity_function(row["cv_skill"], row["job_skill"]),
        axis=1,
    )
    predicted = scores >= threshold

    print()
    print(name)
    print("Precision:", round(precision_score(gold, predicted, zero_division=0), 3))
    print("Recall:", round(recall_score(gold, predicted, zero_division=0), 3))
    print("Confusion matrix:")
    print(confusion_matrix(gold, predicted))