# Dataset -- COMPAS Recidivism (ProPublica)
20260626       Diogo Lopes de Carvalho

## Explainability (Week 13)

**Final model:** XGBoost (config.yaml params), median imputer, no anomaly score, feature selection off (so the model sees all 10 features and SHAP can rank them), tuning off. 5-fold CV on 5,771 development rows (1,443 test rows locked away). **ROC-AUC 0.724 ± 0.017** (train-validation gap +0.034; no-model floor 0.500).

### Global: the 3 most important features

| Rank | Permutation importance (ROC-AUC drop) | Mean \|SHAP\| (probability) |
|---|---|---|
| 1 | priors_count (0.146 ± 0.016) | priors_count (0.140) |
| 2 | age (0.046 ± 0.008) | age (0.062) |
| 3 | age_cat (0.018 ± 0.013) | age_cat (0.055) |

Both methods give the same order: priors_count, then age, then age_cat. The other seven features are far behind (permutation importance ≤ 0.003, mean |SHAP| ≤ 0.015). The two methods measure different things, and this shows in the third feature. Shuffling age_cat costs little ROC-AUC (0.018, with a std almost as large) because the model still has age, which carries the same information. SHAP still gives age_cat almost as much credit as age (0.055 vs 0.062) because the two correlated features share the effect of being young or old. So age_cat is redundant for the score rather than unused, and age as a whole matters more than either column alone suggests.

### Local: two people

**Person 9783: probability 0.85** (more than 4 priors, under 25)
- **SHAP:** starting from the average probability of 0.49, priors_count adds 0.19 and being young adds another 0.15 (age_cat +0.10, age +0.04). The charge degree (+0.02) and sex (+0.01) add very little. Result: 0.85.
- **LIME** (fidelity R² 0.68): "priors > 4" (+0.37), "age ≤ 25" (+0.14) and "age_cat = Less than 25" (+0.13) push the probability up. "No juvenile felonies" (−0.09) pushes it down.

**Person 2656: probability 0.17** (0 to 2 priors, over 45)
- **SHAP:** age lowers the probability by 0.20 (age −0.15, age_cat −0.05) and the low priors_count lowers it by another 0.11. The rest is close to zero. From 0.49 to 0.17.
- **LIME** (fidelity R² 0.23): "0 < priors ≤ 2" (−0.17), "age > 42" (−0.14), "no juvenile felonies" (−0.12) and "age_cat = Greater than 45" (−0.07) push the probability down. Being male (+0.05) pushes it up a little.

**Do they agree?** On the main story, yes. For both people the same two features decide the prediction, priors and age, and they push in the same direction: many priors and young gives a high probability, few priors and old gives a low one. They disagree on juv_fel_count. LIME gives "no juvenile felonies" a clear negative weight (−0.09 and −0.12), while SHAP gives it about 0. Each is right for its own question. SHAP compares with the average person, who also has no juvenile felonies, so having none changes nothing. LIME compares with perturbed samples that break the rule, that is, people who do have juvenile felonies. The same difference in comparison explains why LIME's weights are larger than SHAP's (priors +0.37 vs +0.19).

**Is LIME's fidelity high enough?** For person 9783 (R² 0.68), the local linear model describes the pipeline reasonably well, so it is a useful second opinion. For person 2656 (R² 0.23) it is not: it explains less than a quarter of the pipeline's behaviour around him. There we rely on SHAP, which is exact for tree models (base value + contributions = the model's probability).

Plots: `results/explain_20261212_182549/` (`rankings.png`, `person_<id>.png`). Full report: `results/run_20261212_182549.txt`.


Week 11:
Outliers and anomaly detection on COMPAS: XGBoost, no tuning, ROC-AUC, same 5 folds. New `anomaly` section in `config.yaml` (`method`: none | isolation_forest | lof); the detector is fitted on the training rows of each fold and appends an `anomaly_score` column before feature selection.

**Guess (before running):** the anomaly score will not help much. The people who reoffend are not unusual. They are mostly young people with several priors, which is a common profile in this data. The rare rows (many priors, unusual juvenile records) are already captured by `priors_count` and `age`.

| Run | Anomaly method | Features (final model) | ROC-AUC |
|---|---|---|---|
| 20261125_115326 | none | 2 of 10 | 0.721 ± 0.013 |
| 20261125_115535 | isolation_forest | 2 of 11 | 0.714 ± 0.013 |
| 20261125_115808 | lof | 2 of 11 | 0.715 ± 0.013 |

Features kept (all three runs): age, priors_count. The `anomaly_score` was never kept.

Reoffend rate, development set:

| Method | Top 5% most unusual | Everyone else |
|---|---|---|
| isolation_forest | 0.58 (n = 290) | 0.44 (n = 5481) |
| lof | 0.52 (n = 289) | 0.45 (n = 5482) |

**Was the guess right?** Half right. The most unusual people do reoffend more often (0.58 and 0.52 vs 0.44–0.45), so the outliers are not random. But the score did not help the model: both methods score about 0.006 below the baseline, far less than the variation between folds, so this is a tie at best. Feature selection dropped `anomaly_score` in every run, which suggests it adds nothing once age and priors_count are in: the unusual people are most likely those with many priors, which the model already uses directly. Adding the `anomaly_score` column slightly widened the train-validation gap (+0.027 → +0.034/+0.036), and the false positive rate for African-American defendants rose slightly (0.29 → 0.30–0.31). We keep `method: none`.

Week 10:
Adult end to end: XGBoost, no tuning, ROC-AUC, same 5 folds. Both `main.py` and `predict.py` take the config as an option (`--config`, default `config.yaml`), and each dataset saves its own model (`models/model.joblib` for COMPAS, `models/model_adult.joblib` for Adult).

    python main.py --config config_adult.yaml
    python predict.py data/adult_new.csv predictions.csv --config config_adult.yaml

| Run | Features (final model) | ROC-AUC |
|---|---|---|
| 20261114_191228 | 8 | 0.913 ± 0.016 |
| 20261122_225125 | 7 | 0.911 ± 0.017 |

Features kept: age, education_num, capital_gain, capital_loss, marital_status, occupation, relationship
Predictions: 2,000 rows in, 2,000 rows out (`id`, `probability`, `prediction`)

Both runs perform about the same: the 0.002 gap is far smaller than the variation between folds, and all targets are still met (accuracy 0.861, F1 0.679). The only difference is that feature selection dropped `hours_per_week`, so it adds little once the other features are in. The model relies on age, education, capital gains and losses, and marital and job status; none of the 25 anonymous `v` columns was kept.

Week 9:
Option A: Adult income

Predicts whether a person earns more than 50K USD a year (UCI Adult, 1994 US Census), with the same pipeline as COMPAS: only the config changes.

How to run:
    python main.py                     # COMPAS, unchanged (uses config.yaml)
    python main.py config_adult.yaml   # Adult income

Data: `data/adult_train.csv` (6,000 people) and `data/adult_new.csv` (2,000 new people).
Reports and scoreboard go to `results_adult/`; predictions for the new people go to `predictions_adult_new.csv` (`id`, `probability`, `prediction`; 2,000 rows).

Choices in `config_adult.yaml`
Sensitive attribute: `sex`. It is never a feature and is used only in the fairness report.
`race` is not a feature either, because it is also a sensitive attribute and should not drive an income prediction.
Dropped: `id` (identifier), `fnlwgt` (a census sampling weight, not a characteristic of the person) and `education` (one-to-one with `education_num`, which keeps the order).
Missingness flag on `workclass`: people with `?` there earn > 50K half as often (12% vs 25%), so being missing carries information that imputation alone would lose.
Adult's own validity rules:`age` 17–90, `hours_per_week` 1–99, `capital_gain`/`capital_loss` ≥ 0. COMPAS's `age: {min: 18}` would have erased 74 valid 17-year-olds. `capital_gain = 99999` is the census top code, so it is kept.
The 25 undocumented `v` columns are kept as features, and feature selection decides.

What broke, why, and how is fixed:
| What broke | Why | Fix |
|---|---|---|
| `main.py` could only run COMPAS | the config path was hard-coded | the config is taken as a command-line argument, with `config.yaml` as the default |
| `?` stayed as a category in `workclass`, `occupation` and `native_country` (no error: silent) | `_canonicalize_categories` only touched the columns listed in `canonical_categories`, which were COMPAS's | placeholder tokens are turned into NaN in **every** text column |
| `fairness_report` crashed with `KeyError: 'score_text'` | it always compared with COMPAS's own risk score | that comparison only runs if `score_text` exists; the text is now general |
| COMPAS's validity rules didn't fit | the rules were written for COMPAS | Adult's own rules, in `config_adult.yaml` |
| No predictions for new data | the pipeline only evaluated | after the final refit, `adult_new.csv` is cleaned (without dropping duplicates), predicted, and saved; rows out = rows in |

The COMPAS run (`python main.py`) gives exactly the same results as before.

### Results (5-fold stratified CV on the development set, 4,800 rows)
| Run | Model | Tuning | ROC-AUC | Accuracy | F1 |
|---|---|---|---|---|---|
| No model (always "≤ 50K") | dummy | - | 0.500 | 0.76 | 0.00 |
| 20261114_191228 | xgboost | off | 0.913 ± 0.016 | 0.864 | 0.686 |
| **20261114_200957** | **xgboost** | **on (30 trials, nested CV)** | **0.910 ± 0.014** | **0.859** | **0.674** |
| Target | | | ≥ 0.90 | ≥ 0.855 | ≥ 0.66 |

Both runs reach all three targets. The tuned run is the final model, reported with its honest nested-CV score (optimism = −0.001).

**Features kept (8 of 36):** `age`, `education_num`, `capital_gain`, `capital_loss`, `hours_per_week`, `marital_status`, `occupation`, `relationship`.
**No `v` column was kept**, not even with `min_votes = 1` (chosen by tuning), so none of them got a single vote. The `workclass` missingness flag was not kept either: `occupation` has the same missing rows.

**Fairness (false positive rate by sex, tuned model):** women 0.02, men 0.09.

### Reflection
The hardest assumption to find was the silent one: `?` was only cleaned in COMPAS's columns, so nothing crashed, but `?` would have been treated as a real job category. The targets were reached through a clean config (the right features, with the sampling weight and the redundant column dropped) and XGBoost. Tuning did not improve the score (0.910 vs 0.913, within one standard deviation): the default hyperparameters were already good, and many different settings score almost the same, so these features seem to set the ceiling. Feature selection discarded all 25 anonymous `v` columns as noise. The model ranks people well (AUC 0.91) but is conservative: it misses about 39% of the people who earn > 50K (recall 0.61), and its false positive rate is higher for men than for women, possibly because `relationship` ("Husband"/"Wife") reveals sex indirectly.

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
