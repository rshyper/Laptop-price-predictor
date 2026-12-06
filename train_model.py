"""
LAPTOP PRICE PREDICTION PROJECT
Run: python train_model.py

The numbered comments below explain the complete project workflow.
"""

# ============================================================
# STEP 1: IMPORTING LIBRARIES
# ============================================================
from pathlib import Path
import re
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor, ExtraTreesRegressor,
    GradientBoostingRegressor, AdaBoostRegressor
)
from sklearn.svm import SVR

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "laptop_price.csv"
MODEL_PATH = BASE_DIR / "laptop_price_model.joblib"
EDA_DIR = BASE_DIR / "eda_plots"
RANDOM_STATE = 42


# ============================================================
# STEP 2: IMPORTING THE DATASET
# ============================================================
if not DATA_PATH.exists():
    raise FileNotFoundError(
        "laptop_price.csv was not found. Place it in the same folder as train_model.py."
    )

df = pd.read_csv(DATA_PATH, encoding="latin")
print("\nSTEP 2: DATASET IMPORTED SUCCESSFULLY")
print(df.head())


# ============================================================
# STEP 3: INITIAL DATASET UNDERSTANDING
# ============================================================
print("\nSTEP 3: INITIAL DATASET UNDERSTANDING")
print("\nDataset shape:", df.shape)
print("\nColumn information:")
df.info()
print("\nStatistical summary:")
print(df.describe(include="all").T)
print("\nMissing values:")
print(df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())


# ============================================================
# STEP 4: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================
# EDA plots are saved in the "eda_plots" folder.
EDA_DIR.mkdir(exist_ok=True)

eda_df = df.copy()

# Convert the target to a common numeric column for EDA.
if "Price_euros" in eda_df.columns:
    eda_df["Price"] = pd.to_numeric(eda_df["Price_euros"], errors="coerce") * 110.49
elif "Price" in eda_df.columns:
    eda_df["Price"] = pd.to_numeric(eda_df["Price"], errors="coerce")
else:
    raise ValueError("Dataset must contain Price_euros or Price column.")

eda_df = eda_df.dropna(subset=["Price"])
print("\nSTEP 4: PERFORMING EXPLORATORY DATA ANALYSIS")

# 4.1 Target variable distribution.
plt.figure(figsize=(9, 5))
sns.histplot(eda_df["Price"], kde=True)
plt.title("Distribution of Laptop Prices")
plt.xlabel("Price")
plt.ylabel("Number of Laptops")
plt.tight_layout()
plt.savefig(EDA_DIR / "01_price_distribution.png")
plt.close()

# 4.2 Laptop price by company/brand.
if "Company" in eda_df.columns:
    plt.figure(figsize=(11, 5))
    order = eda_df.groupby("Company")["Price"].median().sort_values(ascending=False).index
    sns.boxplot(data=eda_df, x="Company", y="Price", order=order)
    plt.title("Laptop Price by Brand")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "02_price_by_brand.png")
    plt.close()

# 4.3 Price by laptop type.
if "TypeName" in eda_df.columns:
    plt.figure(figsize=(10, 5))
    sns.boxplot(data=eda_df, x="TypeName", y="Price")
    plt.title("Laptop Price by Type")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "03_price_by_laptop_type.png")
    plt.close()

# 4.4 Relationship between RAM and price.
if "Ram" in eda_df.columns:
    ram_numeric = pd.to_numeric(
        eda_df["Ram"].astype(str).str.upper().str.replace("GB", "", regex=False),
        errors="coerce"
    )
    plt.figure(figsize=(8, 5))
    sns.boxplot(x=ram_numeric, y=eda_df["Price"])
    plt.title("Laptop Price by RAM")
    plt.xlabel("RAM (GB)")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "04_price_by_ram.png")
    plt.close()

# 4.5 Relationship between weight and price.
if "Weight" in eda_df.columns:
    weight_numeric = pd.to_numeric(
        eda_df["Weight"].astype(str).str.lower().str.replace("kg", "", regex=False),
        errors="coerce"
    )
    plt.figure(figsize=(8, 5))
    sns.scatterplot(x=weight_numeric, y=eda_df["Price"], alpha=0.6)
    plt.title("Laptop Price vs Weight")
    plt.xlabel("Weight (kg)")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "05_price_vs_weight.png")
    plt.close()

# 4.6 Numeric correlation heatmap.
numeric_eda = eda_df.copy()
for col in numeric_eda.columns:
    if numeric_eda[col].dtype == "object":
        numeric_eda[col] = pd.to_numeric(numeric_eda[col], errors="coerce")
numeric_eda = numeric_eda.select_dtypes(include=np.number)
if numeric_eda.shape[1] >= 2:
    plt.figure(figsize=(10, 7))
    sns.heatmap(numeric_eda.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "06_correlation_heatmap.png")
    plt.close()

print(f"EDA completed. Graphs saved in: {EDA_DIR}")


# ============================================================
# STEP 5: DATA CLEANING
# ============================================================
def clean_cpu(value):
    parts = str(value).split()
    if not parts:
        return "Unknown"
    first_three = " ".join(parts[:3])
    if first_three in {
        "Intel Core i3", "Intel Core i5", "Intel Core i7", "Intel Core M"
    }:
        return first_three
    if parts[0].lower() == "intel":
        return " ".join(parts[:2]) if len(parts) > 1 else "Intel"
    if parts[0].lower() == "amd":
        return "AMD Processor"
    return parts[0]


def clean_os(value):
    value = str(value)
    if value in ("Windows 10", "Windows 10 S"):
        return "Windows 10"
    if value == "Windows 7":
        return "Windows 7"
    if value in ("Mac OS X", "macOS"):
        return "Mac OS"
    return "Linux/others"


# Work on a separate copy; the original data remains available for EDA.
data = df.copy()
data.drop(columns=["laptop_ID"], errors="ignore", inplace=True)
data.drop_duplicates(inplace=True)

if "Price_euros" in data.columns:
    data["Price"] = pd.to_numeric(data["Price_euros"], errors="coerce") * 110.49
    data.drop(columns=["Price_euros"], inplace=True)
else:
    data["Price"] = pd.to_numeric(data["Price"], errors="coerce")

data.dropna(subset=["Price"], inplace=True)
data = data[data["Price"] > 0].copy()
print("\nSTEP 5: DATA CLEANING COMPLETED")
print("Shape after removing duplicates/invalid target:", data.shape)


# ============================================================
# STEP 6: FEATURE ENGINEERING
# ============================================================
# 6.1 Extract horizontal and vertical screen resolution.
resolution = data["ScreenResolution"].astype(str).str.extract(
    r"(?P<X_Resolution>\d{3,5})x(?P<Y_Resolution>\d{3,5})"
)
data["X_Resolution"] = pd.to_numeric(resolution["X_Resolution"], errors="coerce")
data["Y_Resolution"] = pd.to_numeric(resolution["Y_Resolution"], errors="coerce")

# 6.2 Create binary touchscreen and IPS features.
data["Touchscreen"] = data["ScreenResolution"].str.contains(
    "Touchscreen", case=False, na=False
).astype(int)
data["Ips"] = data["ScreenResolution"].str.contains(
    "IPS", case=False, na=False
).astype(int)

# 6.3 Calculate PPI using the correct formula.
screen_inches = pd.to_numeric(data["Inches"], errors="coerce")
data["PPI"] = np.sqrt(
    data["X_Resolution"] ** 2 + data["Y_Resolution"] ** 2
) / screen_inches.replace(0, np.nan)

data.drop(
    columns=["ScreenResolution", "X_Resolution", "Y_Resolution", "Inches"],
    errors="ignore",
    inplace=True
)

# 6.4 Simplify CPU, RAM, GPU, OS and weight columns.
data["Cpu"] = data["Cpu"].apply(clean_cpu)
data["Ram"] = pd.to_numeric(
    data["Ram"].astype(str).str.upper().str.replace("GB", "", regex=False),
    errors="coerce"
)
data["Gpu"] = data["Gpu"].astype(str).str.split().str[0]
data["OpSys"] = data["OpSys"].apply(clean_os)
data["Weight"] = pd.to_numeric(
    data["Weight"].astype(str).str.lower().str.replace("kg", "", regex=False),
    errors="coerce"
)

# 6.5 Extract capacities from the original Memory column.
def parse_memory(value):
    text = str(value).upper().replace(" ", "")
    totals = {"SSD_GB": 0.0, "HDD_GB": 0.0, "Flash_GB": 0.0, "Hybrid_GB": 0.0}
    pattern = re.compile(r"(\d+(?:\.\d+)?)\s*(TB|GB)")
    for match in pattern.finditer(text):
        amount = float(match.group(1))
        capacity = amount * (1024 if match.group(2) == "TB" else 1)
        context = text[max(0, match.start() - 12):min(len(text), match.end() + 12)]
        if "SSD" in context:
            totals["SSD_GB"] += capacity
        elif "HDD" in context:
            totals["HDD_GB"] += capacity
        elif "HYBRID" in context:
            totals["Hybrid_GB"] += capacity
        else:
            totals["Flash_GB"] += capacity
    return pd.Series(totals)

memory_features = data["Memory"].apply(parse_memory)
data = pd.concat([data.drop(columns=["Memory"]), memory_features], axis=1)

# Product is an identifier-like field with many unique values; exclude it.
data.drop(columns=["Product"], errors="ignore", inplace=True)
data.replace([np.inf, -np.inf], np.nan, inplace=True)

X = data.drop(columns=["Price"])
y = np.log1p(data["Price"].astype(float))

print("\nSTEP 6: FEATURE ENGINEERING COMPLETED")
print("Features used:", X.columns.tolist())


# ============================================================
# STEP 7: SPLITTING DATA INTO TRAINING AND TESTING SETS
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, random_state=RANDOM_STATE
)
print("\nSTEP 7: TRAIN-TEST SPLIT COMPLETED")
print("Training rows:", len(X_train), "| Testing rows:", len(X_test))


# ============================================================
# STEP 8: BUILDING THE PREPROCESSING PIPELINE
# ============================================================
categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
numeric_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_cols),
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric_cols)
    ],
    remainder="drop"
)
print("\nSTEP 8: PREPROCESSING PIPELINE CREATED")
print("Categorical columns:", categorical_cols)
print("Numeric columns:", numeric_cols)


# ============================================================
# STEP 9: MODEL TRAINING AND MODEL COMPARISON
# ============================================================
models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=0.0001, max_iter=20000),
    "KNN": KNeighborsRegressor(n_neighbors=5),
    "Decision Tree": DecisionTreeRegressor(max_depth=12, random_state=RANDOM_STATE),
    "Random Forest": RandomForestRegressor(
        n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
    ),
    "Extra Trees": ExtraTreesRegressor(
        n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05, random_state=RANDOM_STATE
    ),
    "AdaBoost": AdaBoostRegressor(n_estimators=150, random_state=RANDOM_STATE),
    "SVR": SVR(C=100, epsilon=0.1)
}

best_name = None
best_score = -np.inf
best_pipeline = None
cv_results = []

print("\nSTEP 9: COMPARING MODELS USING 5-FOLD CROSS-VALIDATION")
for name, estimator in models.items():
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator)
    ])
    scores = cross_val_score(
        pipeline, X_train, y_train, cv=5, scoring="r2"
    )
    mean_score = float(np.mean(scores))
    cv_results.append({"Model": name, "Mean CV R2": mean_score})
    print(f"{name:20s} Mean CV R2: {mean_score:.4f}")

    if mean_score > best_score:
        best_score = mean_score
        best_name = name
        best_pipeline = pipeline

# Fit only the selected model on the full training split.
best_pipeline.fit(X_train, y_train)

# Save model comparison results.
pd.DataFrame(cv_results).sort_values(
    "Mean CV R2", ascending=False
).to_csv(BASE_DIR / "model_comparison.csv", index=False)


# ============================================================
# STEP 10: MODEL EVALUATION
# ============================================================
predicted_log = best_pipeline.predict(X_test)
actual_price = np.expm1(y_test)
predicted_price = np.maximum(0, np.expm1(predicted_log))

test_r2 = r2_score(actual_price, predicted_price)
test_mae = mean_absolute_error(actual_price, predicted_price)
test_rmse = np.sqrt(mean_squared_error(actual_price, predicted_price))

print("\nSTEP 10: FINAL MODEL EVALUATION")
print("Best model:", best_name)
print(f"Test R2:   {test_r2:.4f}")
print(f"Test MAE:  Rs. {test_mae:,.2f}")
print(f"Test RMSE: Rs. {test_rmse:,.2f}")

# Actual vs predicted plot.
plt.figure(figsize=(7, 6))
sns.scatterplot(x=actual_price, y=predicted_price, alpha=0.65)
limits = [
    min(actual_price.min(), predicted_price.min()),
    max(actual_price.max(), predicted_price.max())
]
plt.plot(limits, limits, "r--")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Laptop Prices")
plt.tight_layout()
plt.savefig(EDA_DIR / "07_actual_vs_predicted.png")
plt.close()


# ============================================================
# STEP 11: SAVING THE BEST MODEL
# ============================================================
options = {
    col: sorted(X[col].dropna().astype(str).unique().tolist())
    for col in categorical_cols
}

model_bundle = {
    "model": best_pipeline,
    "feature_columns": X.columns.tolist(),
    "categorical_cols": categorical_cols,
    "numeric_cols": numeric_cols,
    "options": options,
    "best_model_name": best_name,
    "metrics": {
        "r2": float(test_r2),
        "mae": float(test_mae),
        "rmse": float(test_rmse)
    }
}

joblib.dump(model_bundle, MODEL_PATH)
print("\nSTEP 11: BEST MODEL SAVED SUCCESSFULLY")
print("Model file:", MODEL_PATH)
print("EDA plots folder:", EDA_DIR)
print("Model comparison file:", BASE_DIR / "model_comparison.csv")
