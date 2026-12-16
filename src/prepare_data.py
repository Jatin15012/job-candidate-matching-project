import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

random_seed = 42

project_folder = Path(__file__).resolve().parent.parent
data_folder = project_folder / "data"

cvs = pd.read_csv(data_folder / "cvs.csv")

# Lowercase text and keep word characters, plus signs and number signs.
def clean_text(text):
    text = text.lower()
    words = re.findall(r"[a-z0-9+#.]+", text)
    return " ".join(words)

cvs["clean_text"] = cvs["text"].apply(clean_text)

# First save 30% for validation and final testing.
train_ids, held_out_ids = train_test_split(
    cvs.index,
    test_size=0.30,
    random_state=random_seed,
    stratify=cvs["family"],
)

# Split the held-out candidates equally into validation and test.
validation_ids, test_ids = train_test_split(
    held_out_ids,
    test_size=0.50,
    random_state=random_seed,
    stratify=cvs.loc[held_out_ids, "family"],
)

cvs["split"] = ""
cvs.loc[train_ids, "split"] = "train"
cvs.loc[validation_ids, "split"] = "validation"
cvs.loc[test_ids, "split"] = "test"

cvs.to_csv(data_folder / "prepared_cvs.csv", index=False)

print("CV counts by family and split:")
print(pd.crosstab(cvs["family"], cvs["split"]))
print()
print("Saved data/prepared_cvs.csv")