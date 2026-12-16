import csv
import random
from pathlib import Path

random.seed(42)

# Six pretend job families and their example skills.
families = {
    "data_science": ["python", "sql", "statistics", "machine learning", "pandas"],
    "software": ["python", "java", "testing", "git", "javascript"],
    "analytics": ["sql", "excel", "statistics", "tableau", "reporting"],
    "nlp": ["python", "nlp", "text classification", "word2vec", "pytorch"],
    "cloud": ["aws", "docker", "kubernetes", "linux", "terraform"],
    "security": ["linux", "security", "networking", "incident response", "risk analysis"],
}

project_folder = Path(__file__).resolve().parent.parent
data_folder = project_folder / "data"
data_folder.mkdir(exist_ok=True)

# Make 50 pretend CVs in each family: 300 CVs total.
with open(data_folder / "cvs.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["candidate_id", "family", "skills", "text"])

    number = 1
    for family, skills in families.items():
        for _ in range(50):
            cv_skills = skills.copy()
            random.shuffle(cv_skills)
            text = (
                f"Candidate with experience in {family.replace('_', ' ')}. "
                f"Skills include {', '.join(cv_skills)}. "
                "Worked on team projects, solved problems, and documented results."
            )
            writer.writerow([
                f"candidate_{number:03}",
                family,
                ", ".join(cv_skills),
                text
            ])
            number += 1

# Make one simple pretend job description for each family.
with open(data_folder / "jobs.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["job_id", "family", "skills", "text"])

    for number, (family, skills) in enumerate(families.items(), start=1):
        text = (
            f"We are looking for a {family.replace('_', ' ')} team member. "
            f"Useful skills include {', '.join(skills)}. "
            "The person will work with a team, solve practical problems, "
            "share clear updates, and document their work."
        )
        writer.writerow([f"job_{number:02}", family, ", ".join(skills), text])

# Make 150 pretend positive and 150 pretend negative feedback messages.
positive_messages = [
    "The process was clear and respectful.",
    "The recruiter kept me informed.",
    "The interview was welcoming and useful.",
]
negative_messages = [
    "I received no update after the interview.",
    "The process was confusing and frustrating.",
    "The delay was stressful and communication was poor.",
]

with open(data_folder / "feedback.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["feedback_id", "sentiment", "text"])

    for number in range(1, 301):
        if number % 2 == 0:
            sentiment = "positive"
            message = random.choice(positive_messages)
        else:
            sentiment = "negative"
            message = random.choice(negative_messages)

        writer.writerow([f"feedback_{number:03}", sentiment, message])

print("Created 300 pretend CVs, 6 jobs, and 300 feedback messages.")