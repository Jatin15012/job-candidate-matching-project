from pathlib import Path
import pandas as pd

project_folder = Path(__file__).resolve().parent.parent
jobs_file = project_folder / "data" / "jobs.csv"

jobs = pd.read_csv(jobs_file)

def make_description(family, skills):
    role = family.replace("_", " ")
    skill_list = ", ".join(skills)

    paragraphs = [
        f"""We are seeking a {role} professional to join a collaborative team.
        This is a learning-project job description for a fictional organisation.
        The successful applicant will help deliver reliable work, communicate
        clearly, and solve practical problems that support the team's goals.""",

        f"""In this role, you will plan tasks, examine relevant information, and
        share progress with colleagues. You will document your work so that
        another team member can understand the decisions you made. You will
        review results, notice errors, suggest improvements, and adjust your
        approach when new information becomes available.""",

        f"""Useful skills for this role include {skill_list}. Applicants should
        be able to describe how they have used relevant skills in a project,
        course, or previous role. The team values careful reasoning, clear
        writing, curiosity, and a willingness to learn unfamiliar tools.""",

        f"""You will work with people from different backgrounds and areas of
        expertise. You should be comfortable asking questions, listening to
        feedback, and explaining technical ideas in plain language. The team
        aims to make decisions using relevant evidence and to treat colleagues
        and applicants respectfully.""",

        f"""A suitable applicant may have learned these skills through formal
        education, independent study, work experience, or personal projects.
        We welcome different career paths. Applicants do not need to match
        every listed skill; they should explain their strongest relevant
        experience and where they would need further support or training.""",

        f"""During the first months, the successful applicant will agree on
        achievable goals with their manager, complete an onboarding plan, and
        receive regular feedback. The role is fictional and the description is
        synthetic. It is included only to evaluate text representation and
        ranking methods in a classroom project."""
    ]

    return "\n\n".join(" ".join(paragraph.split()) for paragraph in paragraphs)

jobs["text"] = jobs.apply(
    lambda row: make_description(
        row["family"],
        row["skills"].split(", "),
    ),
    axis=1,
)

jobs.to_csv(jobs_file, index=False)

for _, job in jobs.iterrows():
    print(job["job_id"], "word count:", len(job["text"].split()))

print("Updated data/jobs.csv")