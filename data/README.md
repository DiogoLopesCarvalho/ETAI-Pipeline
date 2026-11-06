# Dataset -- COMPAS Recidivism (ProPublica)
20260626       Diogo Lopes de Carvalho

Week 8:
Feature selection: XGBoost, tuned (nested CV, 30 trials), ROC-AUC, same 5 folds. With selection, select__min_votes (1–3) was tuned together with the model.

| Run | Features (final model) | ROC-AUC (nested) |
|---|---|---|
| Without selection | 10 | 0.727 ± 0.016 |
| With VoteSelector (min_votes tuned) | 2 | 0.725 ± 0.013 |

Corrected paired t-test (with − without): mean diff = −0.003, wins 1/5, p = 0.34
Features kept (min_votes = 3): age, priors_count

Both setups perform about the same. The 0.002 gap is smaller than the variation between folds, and the corrected t-test finds no significant difference (p = 0.34). The final model keeps only age and priors_count, the two features all three voters agreed on. These are the best-known predictors of reoffending in COMPAS, and once the model has them, the other features add very little. The selected min_votes changed across outer folds (2, 1, 2, 1, 2), and 1 and 3 votes tie among the top trials, so how strictly we select hardly matters. We keep selection on: a 2-feature risk score is much easier to explain and audit, and it ranks people as well as the 10-feature model. The only cost is extra training time, since the selector fits three additional models per fold.


Week 7: Gradient Boosting, HistGradientBoosting and Naive Bayes; 8 metrics from out-of-fold probabilities; ROC-AUC as the selection metric.

Results:
Selection metric: ROC-AUC · 5-fold stratified CV (same folds for every run) · tuned = nested CV, 30 Optuna trials

| Model | Untuned | Tuned (nested) ± std | Floor |
|---|---|---|---|
| Gradient boosting | 0.727 | 0.728 ± 0.014 | 0.500 |
| HistGradientBoosting | 0.717 | 0.728 ± 0.015 | 0.500 |
| Oblique random forest | 0.686 | 0.727 ± 0.015 | 0.500 |
| AdaBoost | 0.723 | 0.727 ± 0.014 | 0.500 |
| Random forest | 0.683 | 0.726 ± 0.013 | 0.500 |
| Logistic regression | 0.719 ± 0.014 | — | 0.500 |
| Decision tree | 0.605 | 0.718 ± 0.015 | 0.500 |
| Naive Bayes | 0.685 | 0.705 ± 0.012 | 0.500 |
| Dummy | 0.500 | — | 0.500 |


--> Selection metric: I chose ROC-AUC. COMPAS produces a risk score, and its job is to rank defendants so that those who reoffend get higher scores than those who don't. ROC-AUC measures exactly this since it is the probability that a randomly chosen reoffender receives a higher score than a randomly chosen non-reoffender, and it does not depend on any particular cut-off. 




Week 6:
| Model | Default: CV mean ± std (gap) | Tuned: nested CV mean ± std (gap) | Tuning score (best trial) | Chosen hyperparameters |

 Logistic regression: 0.672 ± 0.013 (+0.003)

 Decision tree: 0.611 ± 0.015 (+0.084) | 0.675 ± 0.020 (+0.009) | 0.680 | 'model_max_depth': 9, 'modelmin_samples_leaf': 101, 'model_criterion': 'gini' 

 Random forest: 0.652 ± 0.017 (+0.080) | 0.680 ± 0.015 (+0.009) | 0.682 | 'model_max_depth': 19, 'modelmin_samples_leaf': 16, 'model_max_features': 'sqrt' 
 
 Oblique random forest | 0.650 ± 0.009 (+0.113) | 0.682 ± 0.014 (+0.011)  | 0.683 | 'model_estimatortreemax_depth': 4, 'modelestimatortreemin_samples_leaf': 2, 'modelestimatorproject_n_components': 10 

 AdaBoost | 0.676 ± 0.012 (+0.006) | 0.682 ± 0.016 (+0.005) | 0.684 | 'model_estimatormax_depth': 4, 'modeln_estimators': 220, 'model_learning_rate': 0.025081156860452335

Among the tuned models, AdaBoost and the oblique random forest reached the highest nested CV accuracy (0.682 ± 0.016 and 0.682 ± 0.014), followed by the random forest (0.680), the decision tree (0.675) and the untuned logistic regression (0.672). However, the lead of the best model is not bigger than the fold-to-fold std (0.014-0.020), since it is only 0.002 above the random forest and 0.010 above the logistic regression, so the models are practically tied. The chosen hyperparameters match how each model works: the decision tree needed large leaves (min_samples_leaf=101) to stop memorizing the training set, the random forest could use deeper trees (max_depth=19) because averaging many trees reduces the variance, and AdaBoost used a low learning rate (0.025) with small trees (max_depth=4). Tuning also reduced the overfitting of the default models, for example the decision tree gap went from +0.084 to +0.009. AdaBoost is the model I would choose, and I would report its nested CV score (0.682 ± 0.016) instead of the best trial score (0.684), because the latter is the maximum over 30 trials and therefore optimistic.


Week 4:
Results After Preprocessing:

Logistic Regression:
Train accuracy: 0.676
Test accuracy:  0.658
Gap (train - test): +0.018


Decision Tree:
Train accuracy: 0.686
Test accuracy:  0.601
Gap (train - test): +0.086

In the logistic regression, the performance gap descreased fron 0.023 to 0.018, concluding that the results remained identical, with a slight increase in test accuracy.
Regarding the decision tree, the training accuracy decreased drastically (from 0.799 to 0.686), indicating that the model was previously memorizing the training set. With the Week 4 preprocessing, the tree fits the training set much less, and while the test accuracy adjusted slighly downward (from 0.604 to 0.601), the overfitting gap was massively reduced (from 0.196 to 0.086).

Dummy:
Train accuracy: 0.549
Test accuracy:  0.550
Gap (train - test): -0.001

The 0.549 training accuracy tells us that the majority class makes up about 55% of the dataset. A dummy model doesn't actually memorize patterns, so it is imposible for it to overfit. This is confirmed by the near zero (or zero) difference between train and test accuracy. Besides this, the near zero gap also proves that the train/test split is perfectly stratified.

Random Forest:
Train accuracy: 0.728
Test accuracy:  0.652
Gap (train - test): +0.075

The random forest achieved a training accuracy of 0.728 and a test accuracy of 0.652, resulting in a controlled overfitting gap of 0.075. It outperforms the single decision tree and the dummy, though it remains slightly behind the logistic regression in overall stability and test performance. 

The Logistic Regression is still the best model.

Week 3:
Results After Cleaning:

Logistic Resgression:
Train accuracy: 0.678
Test accuracy:  0.655
Gap (train - test): +0.023

Decision Tree:
Train accuracy: 0.799
Test accuracy:  0.604
Gap (train - test): +0.196

In the logistic regression, while the training accuracy remained almost identical, the test accuracy had a slight drop, introducing a minor gap. This suggests that the raw data might have contained "noise" that artificially inflated the test performance.
About the decision tree, the training accuracy decreased, indicating that the decision tree was memorizing invalid values. With the data cleaning, the tree fits the training set slightly less, but the test accuracy also adjusted downward, keeping the overfitting gap relatively stable.
Despite this changes, logistic regression remains the superior model.


Week 2:

Logistic Regression:
Train accuracy: 0.679
Test accuracy:  0.680
Gap (train - test): -0.001

Decision Tree:
Train accuracy: 0.829
Test accuracy:  0.628
Gap (train - test): +0.201

The best model is the logistic regression since the test accuracy is better than in the decision tree. The decision tree overfitted (train accuracy much better than the test accuracy).

## The problem

In 2016, ProPublica investigated COMPAS, a risk-assessment algorithm
actually used by courts in Broward County, Florida, to help inform
bail and sentencing decisions. COMPAS scores a defendant's likelihood
of reoffending on a 1-10 scale; judges could see that score when
deciding, among other things, whether someone should be released
before trial. ProPublica obtained COMPAS's scores for thousands of
defendants and matched them against what actually happened over the
following two years, then published the data.

This dataset is that data: each row is one defendant, with their
demographics and criminal history at the time of screening, COMPAS's
own risk score for them, and whether they were actually rearrested
within two years.

**Your task:** predict `two_year_recid` -- will this person be
rearrested within two years? -- from the case facts. Once you have a
model, the more interesting question is the one ProPublica actually
asked: is it equally accurate for everyone, or does it get things
wrong more often, in a particular direction, for some groups than
others? `race` is deliberately excluded from the model's own inputs
(see `config.yaml` and `src/preprocessing.py`) so it can be used
afterward purely to check this, in `src/evaluate.py`.

Before any of that: look at the data first. It comes from a real
system with real data-entry and record-keeping quirks -- don't assume
every column is clean or consistent just because it loads without
error.

## Data dictionary

| column | type | description | notable values |
|--------|------|--------------|------------------|
| `id` | identifier | internal record id | not a model feature |
| `sex` | categorical | defendant's sex | `Male`, `Female` |
| `age` | numeric | defendant's age (years) at screening | |
| `age_cat` | categorical | age bucket | `Less than 25`, `25 - 45`, `Greater than 45` |
| `race` | categorical | defendant's race, as recorded | `African-American`, `Caucasian`, `Hispanic`, `Asian`, `Native American`, `Other`; excluded from model features, used only to audit fairness |
| `juv_fel_count` | numeric | number of prior juvenile felony offenses | |
| `juv_misd_count` | numeric | number of prior juvenile misdemeanor offenses | |
| `juv_other_count` | numeric | number of other prior juvenile offenses | |
| `juvenile_total` | numeric | total juvenile offenses | |
| `priors_count` | numeric | number of prior adult offenses | |
| `prior_offenses` | numeric | number of prior offenses | |
| `age_in_months` | numeric | age expressed in months | |
| `c_charge_degree` | categorical | degree of the current charge | `F` (felony), `M` (misdemeanor) |
| `decile_score` | numeric | COMPAS's own risk score | 1 (lowest risk) to 10 (highest risk); excluded from model features, used only for comparison |
| `score_text` | categorical | COMPAS's own risk category | `Low`, `Medium`, `High`; excluded from model features, used only for comparison |
| `two_year_recid` | binary | **target** -- was this person rearrested within two years? | `0` = no, `1` = yes |

Source: derived from [propublica/compas-analysis](https://github.com/propublica/compas-analysis) (the data behind the "Machine Bias" investigation). Personally-identifying columns (name, date of birth, case numbers, charge descriptions) were removed.
