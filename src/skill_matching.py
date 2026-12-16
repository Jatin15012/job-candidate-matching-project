import re

# Common short forms become one standard spelling.
ALIASES = {
    "py": "python",
    "python3": "python",
    "js": "javascript",
    "jscript": "javascript",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
}

def normalize(skill):
    skill = skill.lower().strip()
    skill = re.sub(r"[^a-z0-9+# ]", "", skill)
    return ALIASES.get(skill, skill)

def levenshtein_distance(first, second):
    # Count the fewest character edits needed to turn one word into another.
    row = list(range(len(second) + 1))

    for i, char_a in enumerate(first, start=1):
        next_row = [i]
        for j, char_b in enumerate(second, start=1):
            next_row.append(min(
                next_row[-1] + 1,
                row[j] + 1,
                row[j - 1] + (char_a != char_b),
            ))
        row = next_row

    return row[-1]

def edit_similarity(first, second):
    first = normalize(first)
    second = normalize(second)
    longest = max(len(first), len(second), 1)
    return 1 - levenshtein_distance(first, second) / longest

def character_jaccard(first, second):
    # Compare the sets of three-letter chunks in each skill.
    first = normalize(first)
    second = normalize(second)

    def trigrams(word):
        if len(word) < 3:
            return {word}
        return {word[i:i + 3] for i in range(len(word) - 2)}

    a = trigrams(first)
    b = trigrams(second)
    return len(a & b) / max(1, len(a | b))

if __name__ == "__main__":
    examples = [
        ("Py", "Python"),
        ("Python3", "Python"),
        ("Java", "JavaScript"),
        ("SQL", "SQL"),
    ]

    for cv_skill, job_skill in examples:
        print(
            cv_skill, "vs", job_skill,
            "| edit:", round(edit_similarity(cv_skill, job_skill), 2),
            "| character Jaccard:", round(character_jaccard(cv_skill, job_skill), 2),
        )