# Rainfall Prediction — Kaggle Playground Series S5E3

Binary classification notebook: predict whether it will rain from weather measurements.

## What I did

- Explored the training data (2,190 rows, all numeric features)
- Median imputation with a missing-value indicator for `winddirection`
- XGBoost classifier in a scikit-learn pipeline
- Stratified train/validation split, then 5-fold cross-validation with a grid search over XGBoost hyperparameters

Validation ROC AUC was 0.909 on the hold-out split, and the best cross-validation score from the grid search was 0.889.

## Result

This was a late submission, made after the competition had closed. The submitted version scored 0.90285 on the private leaderboard, which would have placed it around 52nd, outside the official ranking.

When cleaning this notebook for GitHub, I corrected the final step so the model refit on all the data uses the best parameters found by the grid search. In the original submitted notebook, the final refit used the initial parameters instead, so this cleaned version may not reproduce the exact submitted score.

The data comes from Kaggle and is not included here. Download `train.csv` and `test.csv` from the competition page and place them in a local `data/` folder to run the notebook.
