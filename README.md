# Job Candidate Matching Project

This project compares CVs with job descriptions.
It ranks candidates by how closely their skills and text match the job.
It also classifies candidate feedback as positive or negative.

## How to run

Activate the project environment:
```bash
python3 -m venv .venv
source .venv/bin/activate
```
Install dependencies:

```bash
pip install -r requirements.txt
```

Run the pipeline from the project folder:

```bash
python src/generate_data.py
python src/expand_job_descriptions.py
python src/make_feedback.py
python src/prepare_data.py
python src/tfidf_baseline.py
python src/word2vec_compare.py
python src/rank_candidates.py
python src/compare_word2vec_rankings.py
python src/make_shortlist_pairs.py
python src/train_svm.py
python src/svm_experiments.py
python src/train_neural_network.py
python src/sentiment_models.py
python src/demo.py
```

The demo asks for a job ID such as `job_01` and prints the top candidates with their similarity, skill, and proxy-label model scores. Data and labels are synthetic, so results are for coursework demonstration only.