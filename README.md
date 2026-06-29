---

# 🚀 Features

- End-to-End Machine Learning Pipeline
- Modular Project Structure
- Data Validation
- Data Preprocessing
- Exploratory Data Analysis (EDA)
- Advanced Feature Engineering
- Feature Selection (RFE)
- Hyperparameter Tuning (RandomizedSearchCV & Optuna)
- Multiple Machine Learning Models
- SHAP Explainability
- Feature Importance Analysis
- MLflow Experiment Tracking
- Model Persistence using Joblib
- Cross Validation Module
- Professional Project Structure

---

# 📂 Dataset

**Dataset:** King County House Sales Dataset

Target Variable:

- **price**

Original Features:

- bedrooms
- bathrooms
- sqft_living
- sqft_lot
- floors
- waterfront
- view
- condition
- grade
- sqft_above
- sqft_basement
- yr_built
- yr_renovated
- zipcode
- lat
- long
- sqft_living15
- sqft_lot15

---

# 🏗️ Pipeline

```
Data Ingestion
        │
        ▼
Data Validation
        │
        ▼
Data Preprocessing
        │
        ▼
Exploratory Data Analysis
        │
        ▼
Feature Engineering
        │
        ▼
Train/Test Split
        │
        ▼
Feature Selection (RFE)
        │
        ▼
Optuna Hyperparameter Tuning
        │
        ▼
Model Training
        │
        ▼
Model Evaluation
        │
        ▼
Feature Importance
        │
        ▼
SHAP Explainability
        │
        ▼
MLflow Logging
        │
        ▼
Model Saving
```

---

# 🧠 Feature Engineering

Engineered Features:

- house_age
- total_rooms
- bathroom_bedroom_ratio
- living_lot_ratio
- is_renovated
- luxury_score
- basement_ratio
- quality_space
- sale_month
- log_sqft_living
- log_sqft_lot
- distance_to_seattle
- distance_to_bellevue
- distance_to_redmond
- distance_to_airport
- location_cluster (KMeans Clustering)

---

# 🤖 Models Trained

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- XGBoost Regressor
- LightGBM Regressor

---

# ⚙️ Hyperparameter Optimization

The project includes two tuning approaches:

- RandomizedSearchCV
- Optuna (Bayesian Optimization)

Final model tuning was performed using:

- **100 Optuna Trials**
- **5-Fold Cross Validation**

---

# 📊 Model Evaluation Metrics

The models were evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Percentage Error (MAPE)
- R² Score

Primary Optimization Metric:

- **RMSE**

---

# 🏆 Final Results

| Model | MAE | RMSE | MAPE | R² |
|------|---------:|---------:|------:|------:|
| **LightGBM (Optuna)** | **61,269** | **110,588** | **11.26%** | **0.9191** |
| XGBoost | 62,437 | 113,620 | 11.39% | 0.9146 |
| Random Forest | 70,500 | 138,386 | 12.32% | 0.8733 |
| Linear Regression | 86,579 | 155,219 | 15.42% | 0.8406 |
| Decision Tree | 86,437 | 158,727 | 15.44% | 0.8333 |

🏆 **Best Model:** LightGBM (Optuna Tuned)

---

# 📈 Explainability

The project includes:

- Feature Importance Analysis
- SHAP Summary Plot
- SHAP Feature Importance Plot

These help explain both global feature importance and individual model predictions.

---

# 📦 MLflow

Every experiment logs:

- Hyperparameters
- Training Metrics
- Model Artifacts
- Worst Predictions
- Author Tags
- Experiment Information

Experiment Name:

```
House Price Prediction
```

---

# 💾 Saved Artifacts

```
saved_models/

best_model.pkl

preprocessor.pkl

kmeans.pkl
```

Outputs include:

- Model Comparison
- Correlation Matrix
- SHAP Plots
- Feature Importance
- Worst Predictions
- Optuna Trials
- Best Hyperparameters

---

# 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- LightGBM
- Optuna
- SHAP
- MLflow
- Joblib
- Matplotlib

---

# 📁 Project Structure

```
HousePricePredictor
│
├── data/
├── outputs/
├── saved_models/
├── src/
│   ├── ingestion.py
│   ├── validation.py
│   ├── preprocessing.py
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── feature_selection.py
│   ├── optuna_tuning.py
│   ├── models.py
│   ├── evaluation.py
│   ├── feature_importance.py
│   ├── shap_analysis.py
│   ├── model_saver.py
│   ├── mlflow_utils.py
│   └── cross_validation.py
│
├── main.py
├── requirements.txt
└── README.md
```

---

# ▶️ Running the Project

Clone the repository:

```bash
git clone <repository_url>
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment:

Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the pipeline:

```bash
python main.py
```

---

# 🔮 Future Improvements

- Streamlit Web Application
- Docker Deployment
- Stacking / Blending Models
- CI/CD Integration
- Unit Testing
- Automated Data Validation
- Cloud Deployment
- REST API for Predictions

---
