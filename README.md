# 📊 Sales Prediction Using Python

### CodeAlpha Data Science Internship – Task 4

A Machine Learning project that predicts product sales based on advertising expenditure across different marketing platforms, including TV, Radio, and Newspaper.

The project uses data preprocessing, exploratory data analysis, feature selection, multiple regression algorithms, model evaluation, and advertising impact analysis to understand the relationship between advertising investments and sales performance.

---

## 📌 Table of Contents

1. Project Overview
2. Internship Task Objective
3. Problem Statement
4. Dataset Description
5. Technologies Used
6. Project Structure
7. Installation and Setup
8. Methodology
9. Exploratory Data Analysis
10. Feature Selection
11. Machine Learning Models
12. Model Evaluation
13. Advertising Impact Analysis
14. Sales Prediction
15. Business Insights
16. Results and Findings
17. Limitations
18. Future Improvements
19. How to Run the Project
20. Author

---

## 1. Project Overview

Sales prediction is an important application of Data Science and Machine Learning in business analytics.

Businesses invest in different advertising platforms to promote their products and increase sales. However, understanding which advertising channels contribute most to sales performance can help organizations make better marketing decisions.

This project develops a Machine Learning model that predicts sales based on advertising expenditure.

The project uses the Advertising dataset, which contains advertising expenditure information for three marketing channels:

- TV Advertising
- Radio Advertising
- Newspaper Advertising

Three regression algorithms are implemented and compared:

- Linear Regression
- Decision Tree Regression
- Random Forest Regression

The best-performing model is selected using cross-validation and evaluated using standard regression metrics.

---

## 2. Internship Task Objective

**Task 4: Sales Prediction Using Python**

The objectives specified by CodeAlpha are:

- Predict future sales based on factors such as advertising expenditure, target segment, and platform.
- Prepare data through cleaning, transformation, and feature selection.
- Use regression or time-series models to forecast sales.
- Analyze how changes in advertising impact sales outcomes.
- Deliver actionable insights for business marketing strategies.

This implementation focuses on advertising expenditure and regression-based sales prediction using the available dataset.

---

## 3. Problem Statement

Advertising expenditure is an important factor in business marketing strategies.

However, businesses need to understand how advertising investments across different platforms relate to product sales.

The objective of this project is to:

1. Analyze historical advertising expenditure.
2. Identify relationships between advertising channels and sales.
3. Select relevant features for prediction.
4. Develop and compare regression models.
5. Evaluate prediction performance.
6. Generate sales predictions.
7. Derive useful business insights from the analysis.

---

## 4. Dataset Description

**Dataset Name:** Advertising Dataset

**File Name:** Advertising.csv

**Total Records:** 200

**Total Original Columns:** 5

The dataset contains advertising expenditure and corresponding sales information.

### Dataset Attributes

| Column | Description | Role |
|---|---|---|
| Unnamed: 0 | Original record index | Removed |
| TV | TV advertising expenditure | Input Feature |
| Radio | Radio advertising expenditure | Input Feature |
| Newspaper | Newspaper advertising expenditure | Input Feature |
| Sales | Product sales | Target Variable |

### Dataset Characteristics

- Total records: 200
- Missing values: 0
- Duplicate records: 0
- Numerical features: 3
- Target variable: Sales

The original index column is removed because it does not provide meaningful predictive information.

### Data Cleaning

The following preprocessing operations are performed:

- Removal of unnecessary index column.
- Duplicate record checking and removal.
- Missing-value handling using median imputation for numerical columns.
- Validation of required dataset columns.
- Validation of non-negative numerical values.

No missing values or duplicate records were found in the supplied dataset.

---

## 5. Technologies Used

The project is developed using Python and popular Data Science and Machine Learning libraries.

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning algorithms |
| Joblib | Saving the trained model |
| VS Code | Development environment |

---

## 6. Project Structure

```text
CodeAlpha_Sales_Prediction/
│
├── Advertising.csv
│
├── Sales_Prediction.py
│
├── README.md
│
├── requirements.txt
│
├── visualizations/
│   ├── sales_distribution.png
│   ├── correlation_heatmap.png
│   ├── advertising_vs_sales.png
│   ├── model_comparison.png
│   ├── actual_vs_predicted.png
│   └── advertising_impact.png
│
└── outputs/
    ├── cleaned_advertising_data.csv
    ├── correlation_matrix.csv
    ├── feature_selection.csv
    ├── model_comparison.csv
    ├── model_evaluation.csv
    ├── actual_vs_predicted.csv
    ├── advertising_impact.csv
    └── sales_prediction_model.pkl
```

---

## 7. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Directory

```bash
cd CodeAlpha_Sales_Prediction
```

### Step 3: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 4: Run the Python Program

```bash
python Sales_Prediction.py
```

The program will automatically perform data preprocessing, visualization, model training, evaluation, and sales prediction.

---

## 8. Methodology

The project follows a structured Machine Learning workflow.

### Step 1: Data Loading

The Advertising.csv dataset is loaded using Pandas.

### Step 2: Data Understanding

The dataset is examined using:

- head()
- info()
- describe()
- isnull()
- duplicated()

This helps understand the dataset structure, numerical distributions, and data quality.

### Step 3: Data Cleaning

Unnecessary columns are removed, duplicate records are checked, and missing numerical values are handled.

### Step 4: Exploratory Data Analysis

Exploratory Data Analysis is performed to identify relationships between advertising expenditure and sales.

### Step 5: Feature Selection

SelectKBest with the f_regression scoring function is used to identify the most relevant advertising features.

The two highest-scoring features are selected.

### Step 6: Train-Test Splitting

The dataset is divided into:

- 80% Training Data
- 20% Testing Data

The random state is set to 42 for reproducibility.

### Step 7: Model Training

Three regression algorithms are trained and compared.

### Step 8: Model Evaluation

Cross-validation and regression evaluation metrics are used to assess model performance.

### Step 9: Sales Prediction

The selected model is used to predict sales for new advertising expenditure values.

---

## 9. Exploratory Data Analysis (EDA)

EDA is performed to understand the relationship between advertising channels and sales.

### Correlation Analysis

The correlation between advertising expenditure and sales is:

| Feature | Correlation with Sales |
|---|---:|
| TV | 0.7822 |
| Radio | 0.5762 |
| Newspaper | 0.2283 |

### Interpretation

- TV advertising has the strongest positive correlation with sales.
- Radio advertising also shows a positive relationship with sales.
- Newspaper advertising has a comparatively weaker positive correlation.

These findings help identify which advertising channels have stronger relationships with sales in the dataset.

### Visualizations

The following visualizations are generated:

1. Sales Distribution – Shows the distribution of sales values.
2. Correlation Heatmap – Displays relationships between numerical variables.
3. Advertising vs Sales – Visualizes relationships between individual advertising channels and sales.
4. Model Comparison – Compares regression models using cross-validation MAE.
5. Actual vs Predicted Sales – Evaluates prediction performance visually.
6. Advertising Impact – Displays permutation feature importance.

All visualizations are saved in the `visualizations/` directory.

---

## 10. Feature Selection

Feature selection is performed using:

**SelectKBest with f_regression**

The F-scores obtained are:

| Feature | F-Score |
|---|---:|
| TV | 228.4657 |
| Radio | 85.4161 |
| Newspaper | 9.4765 |

### Selected Features

- TV
- Radio

TV and Radio are selected because they receive the highest F-scores.

Newspaper is excluded from the final prediction pipeline.

This reduces the number of input features while retaining the two strongest features according to the selection method.

---

## 11. Machine Learning Models

Three regression algorithms are implemented.

### 1. Linear Regression

Linear Regression models the relationship between advertising expenditure and sales using a linear equation.

It provides a simple baseline for predicting sales.

### 2. Decision Tree Regression

Decision Tree Regression learns decision rules from the training data.

It can model nonlinear relationships between advertising expenditure and sales.

### 3. Random Forest Regression

Random Forest is an ensemble learning algorithm that combines predictions from multiple decision trees.

It generally provides better predictive performance than an individual decision tree by combining multiple trees.

### Model Selection

Five-fold cross-validation is performed on the training dataset.

Mean Absolute Error (MAE) is used as the scoring metric.

The model with the lowest cross-validation MAE is selected.

---

## 12. Model Evaluation

The models are compared using cross-validation.

### Cross-Validation Results

| Model | Cross-Validation MAE |
|---|---:|
| Linear Regression | 1.2162 |
| Decision Tree | 1.4366 |
| Random Forest | **0.6151** |

### Best Model: Random Forest Regressor

Random Forest achieves the lowest cross-validation MAE and is selected for final evaluation.

### Test Dataset Evaluation

The selected model is evaluated on the independent test dataset.

| Evaluation Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 0.5870 |
| Mean Squared Error (MSE) | 0.4989 |
| Root Mean Squared Error (RMSE) | 0.7063 |
| R² Score | **0.9842** |
| R² Percentage | **98.42%** |

### Interpretation

**MAE = 0.5870**

The average absolute difference between actual and predicted sales is approximately 0.587 sales units.

**RMSE = 0.7063**

The square root of the average squared prediction error is approximately 0.7063 sales units.

**R² Score = 0.9842**

The model explains approximately 98.42% of the variation in sales values in this particular test dataset.

The results indicate that Random Forest performs well on the selected train-test split.

These results do not guarantee the same performance on every future dataset.

---

## 13. Advertising Impact Analysis

Permutation importance is used to understand the contribution of individual features to the selected model's predictive performance.

### Feature Importance Results

| Advertising Feature | Permutation Importance |
|---|---:|
| TV | 1.4055 |
| Radio | 0.5409 |
| Newspaper | 0.0000 |

### Key Findings

- TV advertising has the highest predictive importance.
- Radio advertising provides additional predictive information.
- Newspaper advertising has zero permutation importance in the selected pipeline because it was excluded during feature selection.

Permutation importance measures predictive contribution, not causal impact.

Therefore, these results should not be interpreted as proof that changing advertising expenditure directly causes a particular change in sales.

---

## 14. Sales Prediction

After training, the selected Random Forest model is used to predict sales for new advertising expenditure values.

### Example Input

| Advertising Platform | Expenditure |
|---|---:|
| TV | 200 |
| Radio | 35 |
| Newspaper | 40 |

### Prediction Result

**Predicted Sales: 19.02**

The prediction is generated using the trained model.

Note that Newspaper is not used by the selected model because feature selection retained only TV and Radio.

The trained model is saved using Joblib:

```text
outputs/sales_prediction_model.pkl
```

This allows the model to be reused without training it again.

---

## 15. Business Insights

Based on the analysis, the following insights are obtained:

1. TV advertising has the strongest positive correlation with sales.
2. Radio advertising also has a positive relationship with sales.
3. Newspaper advertising has a weaker correlation with sales.
4. TV advertising has the highest permutation importance in the selected model.
5. Radio advertising provides additional predictive value.
6. Businesses can use advertising and sales analysis to support marketing budget decisions.
7. Advertising strategies should also consider campaign costs, profitability, and other business factors.

These insights can help businesses better understand advertising performance and make data-informed marketing decisions.

---

## 16. Results and Findings

The project successfully implements a complete regression-based sales prediction workflow.

### Final Results

- Dataset records analyzed: 200
- Input advertising features: 3
- Selected features: 2
- Regression algorithms compared: 3
- Best-performing algorithm: Random Forest
- Test R² Score: 98.42%
- Test MAE: 0.5870
- Test RMSE: 0.7063

Random Forest achieved the best cross-validation performance among the three implemented algorithms.

---

## 17. Limitations

The supplied Advertising dataset has certain limitations:

1. It contains only 200 observations.
2. It does not include dates or timestamps.
3. It does not contain customer demographic or target-segment information.
4. It does not provide campaign duration or advertising frequency.
5. It does not contain product prices, profit margins, or marketing costs beyond the advertising expenditure variables.

Therefore, this implementation focuses on regression-based sales prediction rather than chronological time-series forecasting.

The dataset also does not support a detailed target-segment analysis.

---

## 18. Future Improvements

The project can be extended in several ways:

- Incorporate larger and more diverse advertising datasets.
- Include customer demographics and target-segment information.
- Add historical dates for time-series forecasting.
- Experiment with additional regression algorithms.
- Perform hyperparameter tuning.
- Build an interactive sales prediction dashboard.
- Analyze advertising return on investment (ROI) when revenue and cost information is available.
- Deploy the trained model using Flask or Streamlit.

---

## 19. How to Run the Project

Make sure the following files are available:

- Sales_Prediction.py
- Advertising.csv
- requirements.txt

Install the dependencies:

```bash
pip install -r requirements.txt
```

Execute:

```bash
python Sales_Prediction.py
```

The program automatically generates:

- Data analysis results.
- Statistical visualizations.
- Model comparison results.
- Model evaluation metrics.
- Advertising impact analysis.
- Sample sales predictions.
- A saved trained model.

---

## 20. Author

**Project:** Sales Prediction Using Python

**Internship:** CodeAlpha Data Science Internship

**Task:** Task 4 – Sales Prediction

**Domain:** Data Science and Machine Learning

**Language:** Python

---

## Conclusion

This project demonstrates how Machine Learning regression algorithms can be used to predict product sales based on advertising expenditure.

Through data preprocessing, exploratory data analysis, feature selection, model training, and evaluation, the project identifies Random Forest as the best-performing model among the three tested algorithms.

The final model achieves an R² score of 98.42% on the selected test dataset.

The analysis also highlights the relative predictive contributions of TV and Radio advertising, providing useful information for data-driven marketing analysis.

**Thank you for exploring this project!**