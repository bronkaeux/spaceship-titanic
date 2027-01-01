# Spaceship Titanic: who was transported?

My solution for the Kaggle competition [Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic):
predict which passengers of a (fictional) interstellar liner were transported to another dimension, from their travel
records (home planet, cabin, age, cryosleep, spending on board). It is a binary classification task; the metric is accuracy.

**Stack:** Python, pandas, scikit-learn, matplotlib, seaborn. The notebooks are written in Russian.

## Results

Kaggle public leaderboard scores of my submissions (the files are in [`preds/`](preds/), the number in each file name is the score):

| Model | Notebook | Kaggle accuracy |
|---|---|---|
| **Gradient Boosting** | [`08_gradient_boost`](notebooks/08_gradient_boost.ipynb) | **0.80289** |
| SVC | [`04_svc`](notebooks/04_svc.ipynb) | 0.79845 |
| Random Forest (max_depth=13) | [`06_random_forest`](notebooks/06_random_forest.ipynb) | 0.79565 |
| AdaBoost | [`07_ada_boost`](notebooks/07_ada_boost.ipynb) | 0.79167 |
| Logistic Regression | [`02_logistic_regression`](notebooks/02_logistic_regression.ipynb) | 0.78863 |
| Decision Tree | [`05_decision_tree`](notebooks/05_decision_tree.ipynb) | 0.78466 |
| KNN (k=7) | [`03_knn`](notebooks/03_knn.ipynb) | 0.77343 |

The Gradient Boosting notebook was updated after the submission: the number of trees is now chosen by cross-validation
(100 instead of 125), so its new predictions differ slightly from `preds/80289_gr_b.csv`.

## Data preparation and findings

All cleaning and feature engineering is in [`01_data_preparation`](notebooks/01_data_preparation.ipynb):

* The target is balanced (about 50 / 50), so accuracy is a fair metric.
* Spending columns (`RoomService`, `FoodCourt`, `ShoppingMall`, `Spa`, `VRDeck`) have many zeros and long tails.
  Passengers with low spending on `Spa` and `VRDeck` were transported more often.
* Passengers under 18 were transported more often than other ages.
* `PassengerId` is split into a travel group and a number in the group; `Cabin` is split into deck, number and side.
* **Missing `HomePlanet` values are filled from the passenger's travel group.** I checked the hypothesis first:
  no group has passengers from different planets, so the group tells the planet.
  The rest is filled from the most common home planet for the passenger's destination, and vice versa.
* Missing spending is filled with 0, missing age with the mean.
* Name-based features (length of name, first letters) were tried but did not help and were dropped.

The cleaned table is saved to `data/processed/cleaned_df.csv` and used by every model notebook.

## Modelling

Each model has its own notebook ([`02`](notebooks/02_logistic_regression.ipynb)–[`08`](notebooks/08_gradient_boost.ipynb)):
one-hot encoding, an 80/20 train/test split, hyperparameter search with `GridSearchCV` or by plotting the error
against a parameter, evaluation with a confusion matrix and classification report, then a final model trained on all
the data and a submission file.

## Project structure

```
├── data/
│   ├── raw/                Kaggle data: train.csv, test.csv, sample_submission.csv
│   └── processed/          cleaned_df.csv (written by notebook 01)
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_logistic_regression.ipynb
│   ├── 03_knn.ipynb
│   ├── 04_svc.ipynb
│   ├── 05_decision_tree.ipynb
│   ├── 06_random_forest.ipynb
│   ├── 07_ada_boost.ipynb
│   └── 08_gradient_boost.ipynb
├── preds/                  submissions sent to Kaggle (score in the file name)
├── requirements.txt
└── LICENSE
```

## How to run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/
```

Run `01_data_preparation` first, then any model notebook. New submission files are written to `submissions/`.
Tested with Python 3.13 and the library versions in `requirements.txt`.
The data in `data/raw/` comes from the Kaggle competition and is subject to its rules.

## License

Code: [MIT](LICENSE).
