# Customer Churn Prediction

An end-to-end machine learning project that identifies telecom customers who are likely to cancel their service. The repository contains exploratory analysis, data cleaning, model comparison, hyperparameter tuning, a serialized XGBoost model, and an interactive Streamlit application.

The project uses the IBM Telco Customer Churn dataset. It trains an XGBoost classifier inside a preprocessing pipeline and predicts both a churn/stay class and a churn probability for customer information entered in the web interface.

## Features

- Data loading, cleaning, and missing-value handling
- Exploratory data analysis with distribution and churn relationship plots
- One-hot encoding for categorical features
- Standard scaling for numeric features
- Comparison of ten machine learning algorithms
- Stratified five-fold cross-validation
- Grid search hyperparameter tuning
- Serialized final pipeline with preprocessing and classification stages
- Interactive Streamlit interface for individual customer predictions

## Model and Dataset Summary

- **Dataset:** Telco Customer Churn
- **Dataset file:** `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Original size:** 7,043 customer records
- **Target:** `Churn`
  - `Yes`: the customer cancelled the service
  - `No`: the customer retained the service
- **Identifier removed:** `customerID`
- **Feature groups:**
  - Demographics: gender, partner, dependents, senior citizen
  - Account information: tenure, contract, billing, and payment method
  - Services: phone, multiple lines, internet, security, backup, support, and streaming
  - Charges: monthly charges and total charges

## Project Structure

```text
Customer_Churn_Prediction/
|-- app.py
|-- data/
|   `-- WA_Fn-UseC_-Telco-Customer-Churn.csv
|-- models/
|   `-- churn_model.pkl
|-- notebooks/
|   `-- cleaning_training.ipynb
`-- README.md
```

- `notebooks/cleaning_training.ipynb` contains the complete data analysis and model-development workflow.
- `models/churn_model.pkl` is the saved scikit-learn pipeline used by the application.
- `app.py` provides the Streamlit prediction interface.

## Workflow

### 1. Data cleaning

The notebook converts `TotalCharges` to a numeric type. Rows with empty values are filled with `0`, because these records generally represent customers with zero tenure. The `customerID` column is removed because it is an identifier and does not describe churn behavior.

### 2. Feature preparation

The final pipeline performs preprocessing during prediction:

- Categorical features are encoded with `OneHotEncoder(handle_unknown='ignore')`.
- `tenure`, `MonthlyCharges`, and `TotalCharges` are standardized with `StandardScaler`.
- Remaining columns are passed through unchanged.

### 3. Model comparison

The notebook compares the following algorithms:

- Logistic Regression
- K-Nearest Neighbors
- Support Vector Classifier
- Gaussian Naive Bayes
- Bernoulli Naive Bayes
- Decision Tree
- AdaBoost
- Random Forest
- Gradient Boosting
- XGBoost

Cross-validation and grid search are used for the strongest candidates, Gradient Boosting and XGBoost.

### 4. Final model

XGBoost was selected as the final classifier after tuning. The tuned configuration saved in `churn_model.pkl` is:

| Parameter | Value |
|---|---:|
| `n_estimators` | 200 |
| `max_depth` | 2 |
| `learning_rate` | 0.05 |
| `min_child_weight` | 5 |
| `subsample` | 0.9 |
| `colsample_bytree` | 0.9 |
| `reg_alpha` | 0.1 |
| `reg_lambda` | 1 |

The notebook's tuned XGBoost evaluation reported approximately **82.1% test accuracy**. The final pipeline evaluation in the notebook reported approximately **80.1% test accuracy**. Exact results can vary because of model and library versions.

## Results and Insights

The analysis found several patterns associated with higher churn:

- Customers with shorter tenure are more likely to leave.
- Month-to-month contract customers churn more frequently.
- Customers without online security or tech support show higher churn.
- Customers without partners or dependents show higher churn.
- Senior citizens have a higher observed churn rate.
- Gender alone does not appear to provide a strong effect.

These findings are observational and do not by themselves prove that a feature causes customer churn.

## Requirements

Install Python 3.9 or later and the following packages:

```text
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
streamlit
pickle-mixin
```

`pickle-mixin` is not required to run this project because Python's standard `pickle` module is used. The essential runtime packages are:

- `pandas`
- `numpy`
- `scikit-learn`
- `xgboost`
- `streamlit`

Matplotlib and Seaborn are required only when rerunning the notebook's plots.

## Installation

Clone the repository and change to the project directory:

```powershell
git clone https://github.com/kishorilol/churnprediction.git
cd churnprediction
```

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the required packages:

```powershell
python -m pip install --upgrade pip
python -m pip install pandas numpy matplotlib seaborn scikit-learn xgboost streamlit
```

## Running the Application

Run Streamlit from the repository root so `app.py` can find `models/churn_model.pkl`:

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit, enter a customer's details, and select **Predict Churn**.

The app reports:

- A churn probability percentage
- A success message when the customer is likely to stay
- An error message when the customer is likely to churn

## Running the Notebook

Start Jupyter from the repository root:

```powershell
python -m pip install notebook
jupyter notebook
```

Open `notebooks/cleaning_training.ipynb` and run the cells in order.

The notebook expects the dataset at `../data/WA_Fn-UseC_-Telco-Customer-Churn.csv` relative to the notebooks directory, and it saves the model to `../models/churn_model.pkl`.

## Example Prediction

The notebook includes this example customer:

| Field | Example |
|---|---|
| Gender | Female |
| Senior Citizen | 1 |
| Partner | Yes |
| Dependents | Yes |
| Tenure | 72 months |
| Phone Service | Yes |
| Multiple Lines | Yes |
| Internet Service | DSL |
| Contract | Two year |
| Payment Method | Credit card (automatic) |
| Monthly Charges | 88.05 |
| Total Charges | 6425.65 |

The Streamlit application accepts the same values through dropdowns and number inputs.

## Reproducing the Final Model

To rebuild the model, run all notebook cells through the **Final model generation** section. The section:

1. Splits the raw, unencoded features.
2. Builds a `ColumnTransformer` for categorical and numerical columns.
3. Builds a scikit-learn `Pipeline` with the XGBoost classifier.
4. Fits the pipeline.
5. Evaluates train and test predictions.
6. Serializes the complete pipeline to `models/churn_model.pkl`.

Use the pipeline rather than the XGBClassifier alone for new predictions because the pipeline automatically applies the same encoding and scaling used during training.

## Limitations

- Churn probabilities are model estimates, not guarantees.
- The dataset represents historical telecom customers and may not generalize to every market.
- The target classes are imbalanced, so accuracy should be considered alongside precision, recall, F1 score, and ROC-AUC.
- The notebook may show performance differences depending on scikit-learn and XGBoost versions.
- The final pipeline can encode categories not seen during training only if an unknown category is handled by the encoder; the app provides only the dataset's supported UI options.

## License

No license file is currently included in this repository. All rights are reserved unless the repository owner adds a license.
