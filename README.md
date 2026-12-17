# Jamboree Graduate Admission Prediction — Linear Regression

Predicting a student's chance of admission to a graduate programme abroad from GRE, TOEFL, CGPA and profile strength, with full validation of the linear regression assumptions.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-OLS-4051B5)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

---

## Business problem

Jamboree, an education coaching company, wants a tool that tells prospective students their probability of admission and shows which factors matter most, so that counsellors can give targeted advice (test preparation, SOP and LOR coaching, research experience).

## Dataset

500 student profiles, 7 features → target `Chance of Admit` (0–1):

`GRE Score` · `TOEFL Score` · `University Rating` · `SOP` · `LOR` · `CGPA` · `Research`

## Approach

1. **Data cleaning** – dropped ID column, fixed column names, checked nulls and duplicates.
2. **EDA** – distributions, box plots by university rating and research, correlation heatmap, pair plots. `CGPA` (r = 0.88), `GRE` (0.81) and `TOEFL` (0.79) are the strongest predictors.
3. **Modelling** – 80/20 split, standard scaling, then **Linear Regression**, **Ridge** and **Lasso** (scikit-learn) and **OLS** (statsmodels) for coefficient significance.
4. **Feature significance** – p-values showed `University Rating` and `SOP` add little to the OLS model.
5. **Regression assumption tests**
   - Multicollinearity: **VIF** (all < 5)
   - Mean of residuals ≈ 0
   - Linearity: scatter/regression plots and Pearson correlation
   - Homoscedasticity: **Goldfeld–Quandt** test (p = 0.64, no heteroscedasticity)
   - Normality of residuals: Q-Q plots, histograms, **Shapiro–Wilk**
6. **Hyperparameter tuning** – regularisation strength (alpha) for Ridge and Lasso selected by adjusted R².

## Results (Linear Regression)

| Metric | Train | Test |
|---|---|---|
| R² | 0.821 | **0.819** |
| Adjusted R² | 0.818 | 0.805 |
| RMSE | 0.059 | 0.061 |
| MAE | 0.043 | 0.043 |

- The model explains **~82% of the variance** in admission chance.
- Predictions are off by about **4 percentage points** on average (MAE 0.043).
- Train and test scores are nearly identical, so the model is not overfitting.

## Business recommendations

- Build a self-service "admission chance" calculator on the Jamboree site.
- Use the model's weak spots per student to recommend specific coaching (GRE prep, SOP/LOR help, research guidance).
- Collect extra features (work experience, internships, extracurriculars) to improve accuracy.
- Keep Ridge/Lasso in the pipeline for when more, correlated features are added.

## Tech stack

Python · pandas · NumPy · scikit-learn · statsmodels · SciPy · Matplotlib · Seaborn · Google Colab

## Repository contents

```
Linear-regression-for-Jamboree/
├── LR for Jamboree.ipynb   # Full analysis notebook
└── README.md
```

## How to run

```bash
pip install pandas numpy scikit-learn statsmodels scipy matplotlib seaborn jupyter
jupyter notebook "LR for Jamboree.ipynb"
```

Place `Jamboree_Admission.csv` in the same folder as the notebook.

## Skills demonstrated

`Regression modelling` · `Regularisation (Ridge, Lasso)` · `Statistical inference (OLS, p-values)` · `Assumption testing (VIF, Goldfeld–Quandt, Shapiro–Wilk)` · `Feature selection` · `EDA` · `Business recommendations`

## Author

**Bhavesh Baviskar** · [GitHub](https://github.com/BhaveshBaviskar21)
