# CHIPGUARD — Intelligent Bank Personal Loan Classification System

AI-ML-005 | Lasso (L1) vs Ridge (L2) logistic classification with leak-free
SMOTE inside cross-validation folds, deployed as a Flask batch-scoring app.

## Setup
```bash
pip install -r requirements.txt
```

## Train (regenerates models, charts and reports/metrics.json)
```bash
python src/train.py
```

## Run the web app
```bash
python src/app.py
# open http://127.0.0.1:5000
```
Upload a customer CSV (required columns: Age, Experience, Income, Family,
CCAvg, Education, Mortgage, Securities_Account, CD_Account, Online,
CreditCard; ID/ZIPCode optional), choose Lasso or Ridge, and download the
predictions CSV / HTML report / text report. Customers with probability
>= 0.70 are highlighted as high-priority campaign targets.

## Structure
- `data/Bank_Personal_Loan_Modelling.csv` — Universal Bank dataset (5,000 x 14)
- `src/preprocess.py` — shared header normalisation + 3 ratio features
- `src/train.py` — EDA charts, leak-free pipelines, CV, evaluation, model saving
- `src/app.py` — Flask batch prediction app
- `templates/` — upload and results pages
- `models/` — saved Lasso/Ridge pipelines (joblib) + feature list
- `reports/figures/` — all charts and app screenshots used in the report
- `reports/metrics.json` — measured metrics from the training run

## Notes
- Plain Lasso()/Ridge() regressors give no class probability and NaN ROC-AUC
  in cross-validation; the classification form of the same L1/L2 penalties
  (penalised logistic regression) is used. See the comment in `src/train.py`.
- SMOTE exists only inside the imbalanced-learn pipeline, so it is applied
  only to cross-validation training folds — never before the split.
