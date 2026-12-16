import csv
import random
from itertools import product
from pathlib import Path

random.seed(42)

project_folder = Path(__file__).resolve().parent.parent
data_folder = project_folder / "data"
data_folder.mkdir(exist_ok=True)

positive_people = [
    "The recruiter",
    "The coordinator",
    "The interview panel",
    "The scheduling team",
    "The hiring team",
]
positive_actions = [
    "kept me updated",
    "answered my questions clearly",
    "explained the next steps",
    "responded promptly",
    "gave useful feedback",
]
positive_endings = [
    "the process felt respectful",
    "the interview was welcoming",
    "the instructions were clear",
    "the timeline was reasonable",
    "I felt listened to",
    "the experience was organized",
]

negative_people = [
    "The recruiter",
    "The coordinator",
    "The interview panel",
    "The scheduling team",
    "The hiring team",
]
negative_actions = [
    "did not send updates",
    "ignored my questions",
    "changed the schedule without warning",
    "gave no useful information",
    "did not explain the next steps",
]
negative_endings = [
    "the process felt confusing",
    "the interview felt disrespectful",
    "the instructions were unclear",
    "the delay was stressful",
    "I felt ignored",
    "the experience was disorganized",
]

positive_texts = [
    f"{person} {action}, and {ending}."
    for person, action, ending in product(
        positive_people, positive_actions, positive_endings
    )
]
negative_texts = [
    f"{person} {action}, and {ending}."
    for person, action, ending in product(
        negative_people, negative_actions, negative_endings
    )
]

# Pick 150 different examples of each sentiment.
positive_sample = random.sample(positive_texts, 150)
negative_sample = random.sample(negative_texts, 150)

rows = []
for number, text in enumerate(positive_sample, start=1):
    rows.append([f"feedback_pos_{number:03}", "positive", text])
for number, text in enumerate(negative_sample, start=1):
    rows.append([f"feedback_neg_{number:03}", "negative", text])

random.shuffle(rows)

with open(data_folder / "feedback.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["feedback_id", "sentiment", "text"])
    writer.writerows(rows)

print("Created 300 varied feedback examples: 150 positive and 150 negative.")