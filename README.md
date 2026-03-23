
# Land Cover Clustering & Classification of Satellite Images

This project demonstrates basic clustering and supervised classification of land cover using satellite band values. It now includes an enhanced Streamlit web UI for exploration and interactive prediction.

## New features (enhanced)
- Upload your own CSV dataset (must contain a `land_cover` column with integer class labels).
- Retrain the RandomForest from the Streamlit sidebar (adjust `n_estimators`, `test_size`, `random_seed`).
- Interactive dataset preview, descriptive stats, and class distribution plots.
- Model evaluation: accuracy, classification report, confusion matrix heatmap, feature importance.
- Interactive prediction panel with sliders and class probabilities.
- Download trained model as a joblib file and sample CSV.

## Running the project

1) Install dependencies (preferably in a virtual environment):

```powershell
python -m pip install -r requirements.txt
```

2) Run the Streamlit UI (recommended):

```powershell
streamlit run app.py
```

3) Quick scripts (kept for reference):

- Run the simple clustering/classification script:

```powershell
python main.py
```

- Manual terminal prediction script:

```powershell
python manual_predict.py
```

## Notes
- The Streamlit app assumes numeric features. If your dataset includes non-numeric columns, preprocess them first (e.g., encode or drop).
- The default dataset is `data/land_cover_data.csv` but you can upload your own CSV in the UI.
- For a final year project, consider adding: geospatial visualization (raster/vector overlay), explainability (SHAP), cross-validation results, and a small web demo with map tiles.

If you want, I can add SHAP explanations, a demo notebook, or exportable plots for your final report—tell me which next.
