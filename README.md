# 🚛 Spotter Freight Rate Prediction Challenge

An end-to-end machine learning solution developed as part of the Spotter Machine Learning Engineer Assessment. This project includes data exploration, feature engineering, time-based validation, multiple regression models, model comparison, and a production-ready CatBoost model to generate predictions for unseen freight loads.

---

# 📌 Project Overview

The objective of this project is to accurately predict freight rates for unseen shipments using historical transportation data.

The solution follows a complete machine learning workflow:

- Data exploration
- Feature engineering
- Time-based validation
- Baseline model development
- Advanced ensemble models
- Model selection
- Final prediction generation
- Submission validation

---

# 📂 Project Structure

```text
freight-rate-ml-assessment/
│
├── data/
│   ├── train_test.csv
│   ├── validation.csv
│   ├── validation_predictions_template.csv
│   └── december_chart_inputs.csv
│
├── models/
│   ├── final_catboost_model.cbm
│   └── final_model_metadata.json
│
├── reports/
│   ├── baseline_metrics.csv
│   ├── model_comparison_metrics.csv
│   ├── catboost_comparison_metrics.csv
│   └── time_holdout_predictions.csv
│
├── scorer_results/
│   └── candidate_december.png
│
├── src/
│   ├── check_data.py
│   ├── eda.py
│   ├── features.py
│   ├── baseline.py
│   ├── model_comparison.py
│   ├── catboost_comparison.py
│   └── train_final.py
│
├── validation_predictions.csv
├── score.py
├── requirements.txt
└── README.md
```

---

# 📊 Dataset

The dataset contains historical freight loads with pricing information.

### Training Dataset

- 48,000 labeled freight shipments
- Target variable:
  - **posted_rate**

### Validation Dataset

- 12,000 unlabeled freight shipments

### Available Features

- Pickup City
- Delivery City
- Pickup Coordinates
- Delivery Coordinates
- Distance
- Equipment Type
- Weight
- Date
- Market Index
- Quote Signal

---

# 🔍 Exploratory Data Analysis

The dataset was analyzed to understand:

- Missing values
- Feature distributions
- Correlations
- Date range
- Categorical variables
- Target distribution

Important observations:

- Distance showed the strongest relationship with freight rate.
- Weight had only a weak linear correlation.
- Market Index and Quote Signal contributed additional information.
- Freight rates exhibited a right-skewed distribution.

---

# ⚙️ Feature Engineering

Several new features were created to improve model performance.

### Calendar Features

- Month
- Day
- Day of Week
- Day of Year
- Week Number
- Quarter
- Weekend Indicator
- Month Start
- Month End

### Cyclical Time Encoding

- Month Sine
- Month Cosine
- Day-of-Week Sine
- Day-of-Week Cosine
- Day-of-Year Sine
- Day-of-Year Cosine

### Route Features

- Pickup → Delivery Route
- Route + Equipment Combination

### Geographic Features

- Latitude Difference
- Longitude Difference
- Coordinate Displacement
- Haversine Distance
- Road Distance / Haversine Ratio

### Interaction Features

- Weight per Mile
- Distance × Weight
- Distance × Market Index
- Distance × Quote Signal
- Market Index × Quote Signal
- Pricing Signal Interaction
- Distance Squared
- Log Distance
- Log Weight

### Missing Value Indicators

- Weight Missing
- Market Index Missing

---

# 📈 Validation Strategy

A **time-based validation split** was used instead of a random split to better simulate real-world forecasting.

Training Period:

- January 2025 – August 2025

Validation Period:

- September 2025 – October 2025

This approach prevents future information from leaking into model training.

---

# 🤖 Models Evaluated

## 1. Median Baseline

A simple baseline predicting the median freight rate.

---

## 2. Linear Regression

Used only distance as the predictor to establish a stronger baseline.

---

## 3. HistGradientBoosting Regressor

Evaluated using:

- Original Target
- Log-Transformed Target
- Weighted Ensemble

---

## 4. Extra Trees Regressor

Compared against gradient boosting methods.

---

## 5. CatBoost Regressor ⭐ (Final Model)

CatBoost was selected because it naturally handles categorical features and achieved the best validation performance.

---

# 📊 Model Performance

| Model | MAE | RMSE | R² | MAPE |
|------|------:|------:|------:|------:|
| Median Baseline | 1148.92 | 1569.42 | -0.0576 | 70.15% |
| Linear Regression | 196.95 | 654.42 | 0.8161 | 9.88% |
| HistGradientBoosting | 137.25 | 638.32 | 0.8250 | 6.17% |
| HistGradientBoosting (Log Target) | 127.14 | 638.97 | 0.8247 | 5.47% |
| HistGradientBoosting Blend | 124.59 | **636.59** | **0.8260** | 5.44% |
| **CatBoost (Final)** | **120.05** | 637.67 | 0.8254 | **5.27%** |

---

# 📈 Final Improvements

Compared to the baseline Linear Regression model:

- **39.05% reduction in MAE**
- **46.66% reduction in MAPE**
- Improved overall prediction accuracy while maintaining strong generalization.

---

# 🚀 Running the Project

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Data Inspection

```bash
python src/check_data.py
```

---

## Exploratory Data Analysis

```bash
python src/eda.py
```

---

## Baseline Models

```bash
python src/baseline.py
```

---

## Model Comparison

```bash
python src/model_comparison.py
```

---

## CatBoost Comparison

```bash
python src/catboost_comparison.py
```

---

## Train Final Model

```bash
python src/train_final.py
```

---

## Validate Submission

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

---

# 📦 Outputs

The project generates:

- validation_predictions.csv
- Completed December predictions
- Trained CatBoost model
- Model metadata
- Validation reports
- December prediction visualization

---

# 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- CatBoost
- Matplotlib
- Joblib

---

# 📈 Future Improvements

Potential future enhancements include:

- LightGBM comparison
- XGBoost comparison
- Bayesian hyperparameter optimization
- Model explainability using SHAP
- Automated ML pipelines
- Ensemble stacking

---

# 👨‍💻 Author

**Meisum Abbas**

BS Computer Science Graduate

Machine Learning | Data Science | Artificial Intelligence

GitHub: https://github.com/mess-abs1214

LinkedIn: https://www.linkedin.com/in/meisum-abbas-1259ax

# 📄 License

This project was developed as part of a Machine Learning assessment and is intended for educational and portfolio purposes.