# Job Candidate Matching with NLP

## Aim

This project compares CV text with job descriptions and ranks candidates using text similarity and skill matching. It also explores SVM and neural-network classifiers for candidate–job pairs, plus sentiment classification of candidate feedback.

## Data

I generated 300 synthetic CVs across six job families and six corresponding job descriptions. Each expanded job description contains about 272–274 words. Feedback data contains 300 synthetic messages, balanced between positive and negative labels.

CVs were split by candidate into 210 training, 45 validation, and 45 test examples. The candidate–job dataset contains 1,800 pairs. Its labels are proxy labels based on whether the candidate’s family matches the job family; they are not human judgments of actual suitability.

## Methods

Text was lowercased and tokenized with a regular expression. Skill aliases were normalized with rules such as `js` to `javascript` and `sklearn` to `scikit-learn`. The pipeline did not apply lemmatization.

I compared a TF-IDF baseline with Word2Vec CBOW and Skip-gram models using 50- and 100-dimensional vectors and window sizes of 2 and 5. Candidate and job vectors were compared with cosine similarity. I also tested mean and TF-IDF-weighted mean pooling. The hybrid score was calculated as 0.6 × text similarity + 0.4 × skill score; these weights were fixed for the experiment.

For candidate–job classification, I used three features: TF-IDF cosine similarity, CBOW cosine similarity, and skill score. I compared a from-scratch hinge-loss SVM with scikit-learn's LinearSVC, and trained a neural network with one 16-unit hidden layer and ReLU activation. The SVM experiments varied learning rate, regularization strength, and L1/L2 penalty.

For sentiment, I compared TF-IDF and Word2Vec mean-vector inputs with a from-scratch linear SVM and a neural network. Sentiment data was split with stratification to preserve the positive/negative balance.

## Results

On the 270 candidate–job test pairs, the from-scratch SVM, LinearSVC, and neural network each achieved 1.00 accuracy and 1.00 macro-F1. Each confusion matrix contained 225 true negatives and 45 true positives, with no errors.

The sentiment experiment also reported a macro-F1 of 1.00 on its synthetic test set. Skill-pair evaluation reported perfect scores on 100 pairs, but only three pairs were positive and the labels were based on exact skill-name matches.

These scores reflect simple synthetic data and proxy labels. They should not be interpreted as evidence that the models can reliably judge real candidate suitability or sentiment.

| Ranking method | Mean P@10 | Mean Recall@10 | Mean AP | Mean NDCG@10 | Mean MRR |
|---|---:|---:|---:|---:|---:|
| TF-IDF only | 1.000 | 0.200 | 1.000 | 1.000 | 1.000 |
| CBOW only | 0.667 | 0.133 | 0.780 | 0.667 | 0.675 |
| Skip-gram only | 1.000 | 0.200 | 1.000 | 1.000 | 1.000 |
| CBOW plus skills | 1.000 | 0.200 | 1.000 | 1.000 | 1.000 |
| Skip-gram plus skills | 1.000 | 0.200 | 1.000 | 1.000 | 1.000 |

Recall@10 is 0.200 even when P@10 is 1.000 because each job has 50 proxy-relevant candidates and the ranking returns only 10.

TF-IDF, Skip-gram, and both skill-fusion methods ranked the proxy-relevant candidates highly for all six jobs. CBOW alone missed the top 10 for two jobs; adding the skill score improved its results on this dataset. The perfect scores likely reflect the synthetic CVs and family-based labels, which make the matching task unusually clear. More varied, human-labeled data would be needed to compare these methods reliably.

### Word2Vec settings

For CBOW with 50 dimensions and a window size of 2, TF-IDF-weighted mean pooling raised mean P@10 from 0.667 to 1.000. All eight Skip-gram settings achieved 1.000 mean P@10, AP, NDCG@10, and MRR, with Recall@10 of 0.200.

| Model and pooling | Dimensions | Window | Mean P@10 | Mean Recall@10 | Mean AP |
|---|---:|---:|---:|---:|---:|
| CBOW, mean | 50 | 2 | 0.667 | 0.133 | 0.780 |
| CBOW, TF-IDF-weighted mean | 50 | 2 | 1.000 | 0.200 | 1.000 |
| Skip-gram, mean | 50 | 2 | 1.000 | 0.200 | 1.000 |

The models were trained on a small synthetic corpus. These results compare settings on this dataset and do not establish that Skip-gram or weighted pooling will perform better on real CVs.

| Penalty | Learning rate | Lambda | Validation macro-F1 | Final training loss |
|---|---:|---:|---:|---:|
| L2 | 0.001 | 0.01 | 1.000 | 0.032 |
| L1 | 5.000 | 0.01 | 0.911 | 0.230 |
| L2 | 5.000 | 0.01 | 0.911 | 0.201 |
| L2 | 5.000 | 1.00 | 0.455 | NaN |

The very high learning rate reduced validation performance for some settings. The strongest regularization setting shown here became unstable and produced NaN loss.

The saved loss curves decreased during training. The from-scratch SVM loss fell quickly and then stabilized below 0.01; the neural-network training loss declined steadily across its 166 epochs.

![From-scratch SVM training loss](../results/svm_loss_curve.png)

*Figure 1. From-scratch SVM training loss by epoch.*

![Neural-network training loss](../results/neural_network_loss_curve.png)

*Figure 2. Neural-network training loss by epoch.*

## Limitations

The CVs, job descriptions, and feedback messages are synthetic. Candidate–job labels are based on job-family equality, so they do not represent expert judgments of suitability. The perfect classification scores therefore measure performance on this constructed task, not real hiring ability.

The skill-pair sample has only three positive examples, and its labels use exact name matches. Its perfect scores are not strong evidence that the similarity measures handle varied skill names. Text preprocessing lowercases and tokenizes text but does not lemmatize it. Finally, one SVM experiment setting became numerically unstable; its NaN result was excluded from comparisons.

## Conclusion

The experiments produced a working synthetic candidate-ranking pipeline and showed how TF-IDF, Word2Vec, skill scores, and classifiers can be compared. The results are useful as a coursework demonstration, but the synthetic data and proxy labels limit what can be concluded about real recruitment.

## Appendix A: Backpropagation by the chain rule

For one batch of input feature vectors \(X\), the network computes:

\[
Z_1 = XW_1 + b_1,\qquad H = \operatorname{ReLU}(Z_1)
\]

\[
Z_2 = HW_2 + b_2,\qquad P = \operatorname{softmax}(Z_2)
\]

For one-hot labels \(Y\), cross-entropy loss is:

\[
L = -\frac{1}{n}\sum_{i=1}^{n}\sum_{k=1}^{2}Y_{ik}\log(P_{ik})
\]

The softmax and cross-entropy derivative is:

\[
\frac{\partial L}{\partial Z_2} = \frac{P-Y}{n}
\]

Applying the chain rule backward gives:

\[
\frac{\partial L}{\partial W_2}=H^\top\frac{\partial L}{\partial Z_2},
\qquad
\frac{\partial L}{\partial b_2}=\sum_i\frac{\partial L}{\partial Z_{2,i}}
\]

\[
\frac{\partial L}{\partial H}=\frac{\partial L}{\partial Z_2}W_2^\top,
\qquad
\frac{\partial L}{\partial Z_1}
=
\frac{\partial L}{\partial H}\odot \mathbf{1}(Z_1>0)
\]

\[
\frac{\partial L}{\partial W_1}=X^\top\frac{\partial L}{\partial Z_1},
\qquad
\frac{\partial L}{\partial b_1}=\sum_i\frac{\partial L}{\partial Z_{1,i}}
\]

Here, \(\odot\) is element-wise multiplication and \(\mathbf{1}(Z_1>0)\) is the derivative of ReLU. These gradients are used to update the weights and biases during training.

