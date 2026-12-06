# Laptop Price Predictor

## Project workflow
1. Importing libraries and dataset
2. Understanding the dataset
3. Exploratory Data Analysis (EDA)
4. Data cleaning
5. Feature engineering
6. Train-test split
7. Building preprocessing pipeline
8. Model training and comparison using 5-fold cross-validation
9. Model evaluation using R², MAE and RMSE
10. Saving the best model
11. Predicting price through Streamlit

## Files
- `laptop_price.csv`: Original dataset (add this file yourself)
- `train_model.py`: EDA, preprocessing, training and evaluation
- `app.py`: Streamlit web application
- `requirements.txt`: Required Python libraries

## Setup
```bash
pip install -r requirements.txt
```

Place `laptop_price.csv` in this folder. The original dataset should contain columns such as
`Company`, `Product`, `TypeName`, `Inches`, `ScreenResolution`, `Cpu`, `Ram`, `Memory`,
`Gpu`, `OpSys`, `Weight`, and `Price_euros` (or `Price`).

## Train
```bash
python train_model.py
```

EDA graphs are saved in the `eda_plots` folder. Model comparison results are saved in
`model_comparison.csv`. The selected model is saved as `laptop_price_model.joblib`.

## Run the application
```bash
streamlit run app.py
```

The preprocessing steps are included in the scikit-learn Pipeline. Cross-validation is
performed only on the training split; the held-out test split is used for final evaluation.
