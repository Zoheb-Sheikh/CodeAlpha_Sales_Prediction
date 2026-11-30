# ============================================================
# CODEALPHA DATA SCIENCE INTERNSHIP - TASK 4
# SALES PREDICTION USING PYTHON
# ============================================================


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import os
import warnings
import joblib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    KFold
)

from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.inspection import permutation_importance


warnings.filterwarnings("ignore")

# Reproducibility
RANDOM_STATE = 42

# Create output directories
os.makedirs("visualizations", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

sns.set_style("whitegrid")

print("=" * 60)
print("       SALES PREDICTION USING PYTHON")
print("       CODEALPHA INTERNSHIP - TASK 4")
print("=" * 60)


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\n[STEP 1] Loading Dataset...")

df = pd.read_csv("Advertising.csv")

print("\nDataset loaded successfully!")

print("\nFirst 5 records:")
print(df.head())

print("\nDataset shape:")
print(df.shape)


# ============================================================
# 3. DATA UNDERSTANDING
# ============================================================

print("\n[STEP 2] Understanding Dataset...")

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())


# ============================================================
# 4. DATA CLEANING
# ============================================================

print("\n[STEP 3] Data Cleaning...")

# Remove unnecessary index column if present
if "Unnamed: 0" in df.columns:
    df.drop(columns=["Unnamed: 0"], inplace=True)

# Remove duplicate records
df.drop_duplicates(inplace=True)

# Handle missing numerical values
for column in df.select_dtypes(include=np.number).columns:
    df[column] = df[column].fillna(df[column].median())

# Check for missing values again
print("\nMissing values after cleaning:")
print(df.isnull().sum())

# Validate expected columns
required_columns = ["TV", "Radio", "Newspaper", "Sales"]

if not all(column in df.columns for column in required_columns):
    raise ValueError("Dataset does not contain all required columns.")

# Validate numerical values
if (df[required_columns] < 0).any().any():
    raise ValueError("Negative values detected in the dataset.")

print("\nData cleaning completed!")

print("\nCleaned Dataset:")
print(df.head())


# ============================================================
# 5. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

print("\n[STEP 4] Exploratory Data Analysis...")

print("\nCorrelation Matrix:")
correlation = df.corr()

print(correlation)

# Save correlation matrix
correlation.to_csv("outputs/correlation_matrix.csv")


# ============================================================
# 6. DATA VISUALIZATION
# ============================================================

print("\n[STEP 5] Creating Visualizations...")


# 6.1 Sales Distribution

plt.figure(figsize=(8, 5))

sns.histplot(
    df["Sales"],
    kde=True,
    bins=20
)

plt.title("Distribution of Sales")
plt.xlabel("Sales")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig("visualizations/sales_distribution.png")
plt.show()


# 6.2 Correlation Heatmap

plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Heatmap")

plt.tight_layout()
plt.savefig("visualizations/correlation_heatmap.png")
plt.show()


# 6.3 Advertising vs Sales

advertising_features = ["TV", "Radio", "Newspaper"]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for i, feature in enumerate(advertising_features):

    sns.regplot(
        data=df,
        x=feature,
        y="Sales",
        ax=axes[i],
        scatter_kws={"alpha": 0.6}
    )

    axes[i].set_title(f"{feature} Advertising vs Sales")

plt.tight_layout()

plt.savefig("visualizations/advertising_vs_sales.png")

plt.show()


# ============================================================
# 7. FEATURE SELECTION
# ============================================================

print("\n[STEP 6] Feature Selection...")

X = df[["TV", "Radio", "Newspaper"]]

y = df["Sales"]

# Split dataset into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# Feature selection using SelectKBest

selector = SelectKBest(
    score_func=f_regression,
    k=2
)

selector.fit(X_train, y_train)

selected_features = X_train.columns[
    selector.get_support()
].tolist()

feature_scores = pd.DataFrame({
    "Feature": X_train.columns,
    "F_Score": selector.scores_
})

feature_scores = feature_scores.sort_values(
    by="F_Score",
    ascending=False
)

print("\nFeature Selection Results:")
print(feature_scores)

print("\nSelected Features:")
print(selected_features)

feature_scores.to_csv(
    "outputs/feature_selection.csv",
    index=False
)


# ============================================================
# 8. MODEL BUILDING
# ============================================================

print("\n[STEP 7] Building Machine Learning Models...")


# Linear Regression Pipeline

linear_model = Pipeline([
    ("feature_selection", SelectKBest(f_regression, k=2)),
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])


# Decision Tree Regression Pipeline

decision_tree_model = Pipeline([
    ("feature_selection", SelectKBest(f_regression, k=2)),
    ("model", DecisionTreeRegressor(
        max_depth=4,
        min_samples_leaf=3,
        random_state=RANDOM_STATE
    ))
])


# Random Forest Regression Pipeline

random_forest_model = Pipeline([
    ("feature_selection", SelectKBest(f_regression, k=2)),
    ("model", RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=RANDOM_STATE
    ))
])


models = {
    "Linear Regression": linear_model,
    "Decision Tree": decision_tree_model,
    "Random Forest": random_forest_model
}


# ============================================================
# 9. CROSS VALIDATION AND MODEL COMPARISON
# ============================================================

print("\n[STEP 8] Comparing Models Using Cross Validation...")

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

model_results = []

for name, model in models.items():

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="neg_mean_absolute_error"
    )

    mean_mae = -scores.mean()

    model_results.append({
        "Model": name,
        "Cross_Validation_MAE": mean_mae
    })

    print(f"\n{name}")
    print("Cross Validation MAE:", round(mean_mae, 4))


results_df = pd.DataFrame(model_results)

results_df = results_df.sort_values(
    by="Cross_Validation_MAE"
)

print("\nModel Comparison:")
print(results_df)

results_df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)


# Select best model based on training cross-validation

best_model_name = results_df.iloc[0]["Model"]

best_model = models[best_model_name]

print("\nBest Model:", best_model_name)


# ============================================================
# 10. TRAIN BEST MODEL
# ============================================================

print("\n[STEP 9] Training Best Model...")

best_model.fit(X_train, y_train)

print("\nModel training completed!")


# ============================================================
# 11. MODEL EVALUATION
# ============================================================

print("\n[STEP 10] Evaluating Model...")

y_pred = best_model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)


print("\nMODEL PERFORMANCE")
print("-" * 40)

print("Selected Model:", best_model_name)

print("Mean Absolute Error:", round(mae, 4))

print("Mean Squared Error:", round(mse, 4))

print("Root Mean Squared Error:", round(rmse, 4))

print("R2 Score:", round(r2, 4))

print("R2 Percentage:", round(r2 * 100, 2), "%")


# Save evaluation results

evaluation_results = pd.DataFrame({
    "Metric": [
        "MAE",
        "MSE",
        "RMSE",
        "R2 Score"
    ],
    "Value": [
        mae,
        mse,
        rmse,
        r2
    ]
})

evaluation_results.to_csv(
    "outputs/model_evaluation.csv",
    index=False
)


# ============================================================
# 12. ACTUAL VS PREDICTED SALES
# ============================================================

print("\n[STEP 11] Actual vs Predicted Sales...")

comparison = pd.DataFrame({
    "Actual Sales": y_test.values,
    "Predicted Sales": y_pred
})

print(comparison.head(10))

comparison.to_csv(
    "outputs/actual_vs_predicted.csv",
    index=False
)


plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    y_pred,
    alpha=0.7
)

min_value = min(y_test.min(), y_pred.min())
max_value = max(y_test.max(), y_pred.max())

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--"
)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")

plt.title("Actual vs Predicted Sales")

plt.tight_layout()

plt.savefig("visualizations/actual_vs_predicted.png")

plt.show()


# ============================================================
# 13. MODEL COMPARISON VISUALIZATION
# ============================================================

print("\n[STEP 12] Model Comparison Visualization...")

plt.figure(figsize=(9, 5))

sns.barplot(
    data=results_df,
    x="Model",
    y="Cross_Validation_MAE"
)

plt.title("Model Comparison - Cross Validation MAE")

plt.ylabel("Mean Absolute Error")

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig("visualizations/model_comparison.png")

plt.show()


# ============================================================
# 14. ADVERTISING IMPACT ANALYSIS
# ============================================================

print("\n[STEP 13] Advertising Impact Analysis...")

# Pearson correlation with sales

sales_correlation = df.corr()["Sales"].drop("Sales")

print("\nAdvertising Correlation with Sales:")

print(
    sales_correlation.sort_values(
        ascending=False
    )
)


# Permutation importance

importance = permutation_importance(
    best_model,
    X_test,
    y_test,
    n_repeats=20,
    random_state=RANDOM_STATE,
    scoring="r2"
)

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance.importances_mean
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nAdvertising Feature Importance:")
print(importance_df)

importance_df.to_csv(
    "outputs/advertising_impact.csv",
    index=False
)


plt.figure(figsize=(8, 5))

sns.barplot(
    data=importance_df,
    x="Importance",
    y="Feature"
)

plt.title("Advertising Feature Importance")

plt.tight_layout()

plt.savefig("visualizations/advertising_impact.png")

plt.show()


# ============================================================
# 15. BUSINESS INSIGHTS
# ============================================================

print("\n[STEP 14] Generating Business Insights...")

print("\n" + "=" * 60)

print("                 BUSINESS INSIGHTS")

print("=" * 60)

# Most correlated advertising channel

strongest_correlation = sales_correlation.idxmax()

print(
    f"\n1. {strongest_correlation} advertising "
    "has the strongest positive correlation with sales."
)

# Most important feature according to permutation importance

most_important = importance_df.iloc[0]["Feature"]

print(
    f"\n2. {most_important} advertising "
    "has the highest permutation importance "
    "for the selected model."
)

# Least important feature

least_important = importance_df.iloc[-1]["Feature"]

print(
    f"\n3. {least_important} advertising "
    "has the lowest permutation importance "
    "for the selected model."
)

print(
    "\n4. Businesses should evaluate advertising "
    "channels based on their contribution to "
    "predicted sales and campaign costs."
)

print(
    "\n5. Advertising relationships in this dataset "
    "are observational and do not independently "
    "prove that increasing spending causes sales growth."
)

print("\n" + "=" * 60)


# ============================================================
# 16. SALES PREDICTION FUNCTION
# ============================================================

print("\n[STEP 15] Creating Sales Prediction Function...")


def predict_sales(tv, radio, newspaper):

    new_data = pd.DataFrame({
        "TV": [tv],
        "Radio": [radio],
        "Newspaper": [newspaper]
    })

    prediction = best_model.predict(new_data)

    return prediction[0]


# Example prediction

sample_prediction = predict_sales(
    tv=200,
    radio=35,
    newspaper=40
)

print("\nExample Sales Prediction:")

print("TV Advertising: 200")
print("Radio Advertising: 35")
print("Newspaper Advertising: 40")

print(
    "Predicted Sales:",
    round(sample_prediction, 2)
)


# ============================================================
# 17. SAVE TRAINED MODEL
# ============================================================

print("\n[STEP 16] Saving Trained Model...")

joblib.dump(
    best_model,
    "outputs/sales_prediction_model.pkl"
)

print("\nTrained model saved successfully!")

print("\nModel location:")
print("outputs/sales_prediction_model.pkl")


# ============================================================
# 18. SAVE CLEANED DATASET
# ============================================================

df.to_csv(
    "outputs/cleaned_advertising_data.csv",
    index=False
)


# ============================================================
# 19. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)

print("             PROJECT COMPLETED SUCCESSFULLY")

print("=" * 60)

print("\nDataset Records:", len(df))

print("Selected Model:", best_model_name)

print("Model R2 Score:", round(r2, 4))

print("Model MAE:", round(mae, 4))

print("\nGenerated Files:")

print("1. Cleaned Dataset")
print("2. Correlation Matrix")
print("3. Feature Selection Results")
print("4. Model Comparison")
print("5. Model Evaluation")
print("6. Actual vs Predicted Results")
print("7. Advertising Impact Analysis")
print("8. Trained Machine Learning Model")

print("\nVisualizations saved in:")
print("visualizations/")

print("\nOutputs saved in:")
print("outputs/")

print("\nThank you!")

print("=" * 60)