# Streamlit UI Guide — Land Cover Classification System

This document explains the Streamlit app user interface and how each section is used. Place this file in the project root and refer to it when preparing screenshots or writing your report.

## Top header
- Title: "Land Cover Classification System" — a high-contrast header that identifies the app.

## Sidebar (left)
- Upload CSV: Upload your own dataset (CSV). The CSV must contain a `land_cover` column with integer class labels (e.g., 0, 1, 2...).
- Test size: Adjust what fraction of the dataset is used as the test set during training (default 0.2).
- RandomForest n_estimators: Increase/decrease the number of trees in the RandomForest model.
- Random seed: Set the random state for reproducibility.
- Retrain model: Click to train (or retrain) the model with the current parameters and dataset. Training runs locally in the app session.

## Left column — Dataset & quick actions
- Dataset Preview: Shows the first rows of your dataset so you can check column names and sample values.
- Dataset summary: Displays descriptive statistics for numeric columns (mean, std, min, max).
- Class distribution: A bar chart showing how many records exist per `land_cover` class. Useful to notice class imbalance.
- Download sample data: Download the currently loaded dataset as CSV.

## Right column — Training & Evaluation
- Training: The app splits the dataset using the chosen `test_size` and trains a RandomForest classifier. Training progress and completion are shown.
- Test set accuracy: A quick metric showing model accuracy on the held-out test set.
- Classification report: Precision / recall / f1-score per class shown in a table for a detailed look at model performance.
- Confusion matrix: Heatmap showing true vs predicted classes to identify misclassification patterns.
- Feature importance: If the model exposes feature importances, a bar chart shows which features are most influential.
- Download trained model: A button to download the trained RandomForest model as a `joblib` file for later reuse.

## Interactive Prediction (bottom)
- Sliders: Dynamically generated sliders for each numeric feature in the dataset. They are initialized using that feature's median and bounded by min/max values from the dataset.
- Predict button: Uses the currently loaded/trained model to predict the class for the slider-selected sample.
- Probability chart: If available, shows prediction probabilities across classes.

## Tips & Notes
- Data requirements: The app expects numeric feature columns and a numeric `land_cover` column. If your CSV has text/categorical columns, encode or drop them before upload.
- Reproducibility: Use the Random seed field to reproduce train/test splits and model results across runs.
- Performance: For large datasets (>100k rows) training may take noticeable time; consider sampling or using fewer `n_estimators` during development.
- Extensions for final project: Add SHAP explainability, cross-validation plots, and geospatial visualizations (maps) for richer analysis.

If you want, I can embed this guide directly into the app (an About/Help expander) or convert it to a PDF export for inclusion in your thesis.
