import random
from itertools import product
from pathlib import Path

import pandas as pd

random.seed(42)

project_folder = Path(__file__).resolve().parent.parent
data_folder = project_folder / "data"
results_folder = project_folder / "results"
results_folder.mkdir(exist_ok=True)

cvs = pd.read_csv(data_folder / "cvs.csv")
jobs = pd.read_csv(data_folder / "jobs.csv")

cv_skills = sorted({
    skill.strip()
    for skills in cvs["skills"]
    for skill in skills.split(",")
})

job_skills = sorted({
    skill.strip()
    for skills in jobs["skills"]
    for skill in skills.split(",")
})

# Make all possible CV-skill and job-skill pairs, then pick 100.
pairs = list(product(cv_skills, job_skills))
sample = random.sample(pairs, 100)

sheet = pd.DataFrame(sample, columns=["cv_skill", "job_skill"])
sheet["gold_match"] = ""  # You will fill this in by hand.

sheet.to_csv(results_folder / "skill_pairs_to_label.csv", index=False)
print("Created results/skill_pairs_to_label.csv with 100 pairs.")