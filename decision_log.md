# Decision log

## 16 December 2026

- I created a synthetic dataset because the assessment allows synthetic data.
- The dataset has 300 CVs in 6 job families, 6 expanded job descriptions (about 272–274 words each), and 300 feedback messages.
- I used random seed 42 so I can recreate the same data.
- I split candidates into training, validation, and test groups. Each candidate belongs to one group.
- The family-based labels are practice labels. They do not prove a candidate is qualified.
- Ran the ranking comparison for TF-IDF, CBOW, skip-gram, and combined scores.
- The synthetic ranking scores were very high because the generated text contains explicit family and skill clues. These results do not show performance on real hiring data.
- Compared CBOW and skip-gram with 50 and 100 dimensions and window sizes 2 and 5. Trained on training CV text only. The corpus is small and repetitive, so nearby-word results are limited.
- Compared L1 and L2 with several learning rates and lambda values on validation candidates. Most settings scored perfectly on this simple synthetic task. L2 with learning rate 5.0 and lambda 1.0 overflowed, so I recorded it as unstable.

After rebuilding the candidate–job pairs, I reran the SVM experiments. Most settings scored highly on validation. The L2 model with learning rate 5 and lambda 1 became unstable, producing overflow warnings and NaN loss, so I excluded that result from comparisons.