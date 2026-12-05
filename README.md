# Spaceship Titanic: who was transported?

Binary classification on the Kaggle competition [Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic):
predict which of ~13,000 passengers of a (fictional) interstellar liner were transported to another dimension, from their
travel records: home planet, cabin, age, cryosleep status and spending on board.

**Stack:** Python, pandas, scikit-learn, XGBoost, LightGBM, CatBoost, matplotlib/seaborn.

## Results

All models use the same preprocessing pipeline and the same 5-fold cross-validation. Folds keep every travel group
together (`StratifiedGroupKFold`, fixed seed), because group members usually share the outcome and splitting them
would inflate the score. The metric is accuracy, the one Kaggle uses. Higher is better.

| Model | CV accuracy | ± std |
|---|---|---|
| CatBoost | **0.8163** | 0.0068 |
| **Ensemble** (CatBoost + XGBoost + GradientBoosting) | **0.8159** | |
| XGBoost | 0.8144 | 0.0097 |
| GradientBoosting | 0.8127 | 0.0091 |
| LightGBM | 0.8125 | 0.0072 |
| RandomForest | 0.8102 | 0.0059 |
| SVC | 0.8003 | 0.0074 |
| AdaBoost | 0.7898 | 0.0110 |
| DecisionTree | 0.7836 | 0.0090 |
| KNN | 0.7820 | 0.0050 |
| LogisticRegression | 0.7757 | 0.0062 |

The full table is in [`reports/cv_results.csv`](reports/cv_results.csv).

**Kaggle public leaderboard: 0.80500 accuracy** for the ensemble submission.
An earlier version of this project (separate notebooks per model, a single random hold-out split) scored 0.80289 with
gradient boosting. The cross-validation score is about 1 point higher than the leaderboard score, a usual gap for this competition.

## Key findings

* **CryoSleep is the strongest single signal:** 82 % of sleeping passengers were transported, against 33 % of awake ones.
* **Spending tells a similar story:** transported passengers spent far less on luxury amenities (`Spa`, `VRDeck`, `RoomService`).
  Sleeping passengers and children under 13 never spend anything, which allows missing values to be filled with logic instead of averages.
* **Travel groups matter:** everyone in a group (the `gggg` part of `PassengerId`) comes from the same planet, so a
  missing home planet is taken from the group. Solo travellers were transported less often than people in groups.
* **Where you sleep matters:** decks B and C and the starboard side had higher transport rates.
* **Gradient boosting wins, but only by a little.** Boosting models reach about 81.5 %, linear and distance-based models
  2-4 points less: the signal is in interactions that trees capture. The top boosting models are almost perfectly correlated (≈0.98),
  so averaging them gives no real gain.
* **The model knows when it is unsure:** for about half the passengers it is confident and wrong only ~4 % of the time;
  passengers from Earth and awake passengers who spent nothing are the hardest cases.

## Approach

1. **EDA** ([`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb)): target, missing values, spending, cryosleep, age, groups, cabins.
2. **Feature engineering** ([`src/spaceship_titanic/preprocessing.py`](src/spaceship_titanic/preprocessing.py)):
   `Cabin` split into deck / number / side, `PassengerId` into travel group, group and family size, `TotalSpend`,
   `NoSpend`, `AgeGroup`, and rule-based fills (home planet from the group, zero spending in cryosleep and for children,
   cryosleep from spending). These rules never use the target.
   Everything learned from data statistics (medians, most frequent values, one-hot categories, scaling) sits inside a
   scikit-learn `Pipeline`, so it is fitted on training folds only and does not leak.
3. **Modelling** ([`notebooks/02_modeling.ipynb`](notebooks/02_modeling.ipynb), [`src/spaceship_titanic/models.py`](src/spaceship_titanic/models.py)):
   10 classifiers compared on identical folds, a soft-voting ensemble of the 3 best, error analysis and feature importance.

## Project structure

```
├── data/raw/                  Kaggle data: train.csv, test.csv, sample_submission.csv
├── notebooks/
│   ├── 01_eda.ipynb           exploratory analysis and feature ideas
│   └── 02_modeling.ipynb      model comparison, ensemble, error analysis
├── reports/cv_results.csv     cross-validation results
├── src/spaceship_titanic/
│   ├── preprocessing.py       loading, feature engineering, preprocessing pipeline
│   ├── models.py              model definitions, ensemble, cross-validation
│   └── train.py               runs everything and writes the submission
├── requirements.txt
└── LICENSE
```

## How to run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.spaceship_titanic.train   # CV table + submissions/submission.csv (about 2 minutes)
jupyter notebook notebooks/             # or open the notebooks
```

Tested with Python 3.13. The data in `data/raw/` comes from the Kaggle competition and is subject to its rules.

## License

Code: [MIT](LICENSE).
