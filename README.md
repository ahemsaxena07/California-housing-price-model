# California Housing Price Prediction

A machine learning project that predicts median house values in California districts using scikit-learn.

## What it does

- Explores the data and makes a stratified train/test split by income category
- Preprocesses it with a scikit-learn pipeline (median imputation, scaling, one-hot encoding, KMeans geographic features)
- Compares Linear Regression and Decision Tree models
- Tunes a Random Forest with grid search and randomized search
- Checks feature importances and evaluates on the test set
- Saves the final model with `joblib`

## Tech stack

Python, NumPy, pandas, SciPy, scikit-learn, Matplotlib, Jupyter

## Setup

```bash
git clone https://github.com/ahemsaxena07/California-housing-price-model.git
cd California-housing-price-model
conda create -n ml -c conda-forge python=3.12 numpy pandas scipy scikit-learn matplotlib jupyter
conda activate ml
jupyter notebook
```

Then open `californiahousingpredict.ipynb` and run the cells from top to bottom.

## Using the saved model

```python
import joblib

# run the notebook first to create the .pkl file
model = joblib.load("my_california_housing_model.pkl")
predictions = model.predict(new_data)  # DataFrame with the training columns
```

## Results

The tuned Random Forest has a **test set RMSE of about $43,530**. Median income is the most important feature.

| Model | RMSE | Measured on |
|---|---|---|
| Linear Regression | $68,233 | training set |
| Decision Tree | $68,691 | 10-fold cross-validation (mean) |
| Random Forest (tuned) | $43,530 | test set |

These are measured on different data, so they are not a strict like-for-like comparison. The first two models also use simpler preprocessing, without the KMeans features.

## Acknowledgements

Based on the California housing project in *Hands-On Machine Learning* by Aurélien Géron.
