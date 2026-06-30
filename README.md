# 🏡 House Price Prediction using Machine Learning

![Python](https://img.shields.io/badge/Python-3.12-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange)
![LightGBM](https://img.shields.io/badge/LightGBM-Gradient%20Boosting-green)
![XGBoost](https://img.shields.io/badge/XGBoost-Ensemble-red)
![Optuna](https://img.shields.io/badge/Optuna-Hyperparameter%20Optimization-purple)
![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-blue)
![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-yellow)
![License](https://img.shields.io/badge/License-MIT-success)

---

# 📖 Project Overview

This project is a complete **end-to-end Machine Learning pipeline** for predicting residential house prices using the **King County House Sales Dataset**.

The objective is not only to build an accurate prediction model but also to demonstrate industry-standard Machine Learning practices including:

- Data Validation
- Data Preprocessing
- Exploratory Data Analysis
- Advanced Feature Engineering
- Recursive Feature Elimination (RFE)
- Hyperparameter Optimization using Optuna
- Ensemble Learning (Stacking)
- Model Explainability using SHAP
- Experiment Tracking using MLflow
- Model Persistence
- Professional Modular Project Structure

The project follows a production-style workflow and emphasizes **reproducibility, interpretability, and maintainability** in addition to predictive performance.

---

# 🎯 Problem Statement

House prices depend on numerous factors such as:

- Location
- Living Area
- House Quality
- Age
- Renovation History
- Nearby Amenities
- Geographic Position

The goal of this project is to build a machine learning system capable of accurately estimating house prices by combining advanced feature engineering, optimized machine learning models, and explainable AI techniques.

The primary optimization objective is minimizing the **Root Mean Squared Error (RMSE)** while maintaining strong generalization performance.

---
# 🚀 Features

This project implements a complete machine learning workflow following industry best practices.

### 📊 Data Engineering
- Data Ingestion
- Data Validation
- Data Cleaning
- Missing Value Handling
- Duplicate Detection
- Data Type Validation

### 🔍 Data Analysis
- Exploratory Data Analysis (EDA)
- Correlation Analysis
- Distribution Analysis
- Outlier Detection
- Feature Relationship Visualization

### ⚙️ Feature Engineering
- House Age Calculation
- Total Rooms
- Bathroom-to-Bedroom Ratio
- Living Area to Lot Size Ratio
- Renovation Flag
- Luxury Score
- Basement Ratio
- Quality Space
- Grade × View Interaction Feature
- Log Transformation
- Sale Month Extraction
- Geographic Distance Features
- KMeans Location Clustering

### 🤖 Machine Learning
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- XGBoost Regressor
- LightGBM Regressor
- Stacking Regressor (LightGBM + XGBoost)

### 🎯 Model Optimization
- Recursive Feature Elimination (RFE)
- RandomizedSearchCV
- Optuna Hyperparameter Optimization
- Bayesian Optimization
- 5-Fold Cross Validation

### 📈 Explainability
- SHAP Summary Plot
- SHAP Feature Importance
- Tree Feature Importance
- Worst Prediction Analysis

### 📊 Experiment Tracking
- MLflow Experiment Tracking
- Hyperparameter Logging
- Metrics Logging
- Model Artifact Logging
- Training Time Logging

### 💾 Model Deployment Support
- Model Serialization using Joblib
- Preprocessor Saving
- KMeans Model Saving
- Automatic Parameter Reloading

---

# 📂 Dataset

**Dataset Name**

King County House Sales Dataset

The dataset contains residential house sales from King County, Washington, USA.

### 🎯 Target Variable


price


### 📌 Original Features

| Feature | Description |
|----------|-------------|
| id | Unique house identifier |
| date | House sale date |
| price | Sale price (Target Variable) |
| bedrooms | Number of bedrooms |
| bathrooms | Number of bathrooms |
| sqft_living | Interior living area (sq ft) |
| sqft_lot | Lot size (sq ft) |
| floors | Number of floors |
| waterfront | Waterfront property indicator |
| view | View quality score |
| condition | Overall condition |
| grade | Construction/design quality |
| sqft_above | Living area above ground |
| sqft_basement | Basement area |
| yr_built | Year house was built |
| yr_renovated | Year renovated |
| zipcode | ZIP Code |
| lat | Latitude |
| long | Longitude |
| sqft_living15 | Average living area of nearby homes |
| sqft_lot15 | Average lot size of nearby homes |

---

# 🏗️ Machine Learning Pipeline


                    King County Dataset
                             │
                             ▼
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
                  Train / Test Split
                             │
                             ▼
            Recursive Feature Elimination
                             │
                             ▼
        Optuna Hyperparameter Optimization
                             │
                             ▼
              Multiple Model Training
                             │
          ┌──────────┬────────────┬──────────┐
          ▼          ▼            ▼          ▼
     LightGBM    XGBoost    RandomForest  Linear
          │
          ▼
      Stacking Ensemble
          │
          ▼
      Model Evaluation
          │
          ▼
     Feature Importance
          │
          ▼
      SHAP Analysis
          │
          ▼
     MLflow Experiment Tracking
          │
          ▼
        Model Persistence


---
# 🧠 Feature Engineering

Feature engineering was one of the most important parts of this project. Instead of relying only on the original dataset features, multiple domain-inspired features were created to improve the predictive performance of the models.

## Engineered Features

| Feature | Description |
|----------|-------------|
| house_age | Current Year − Year Built |
| total_rooms | Bedrooms + Bathrooms |
| bathroom_bedroom_ratio | Bathrooms per Bedroom |
| living_lot_ratio | Living Area / Lot Size |
| is_renovated | Binary flag indicating renovation |
| luxury_score | Grade + View + Waterfront |
| basement_ratio | Basement Area / Living Area |
| quality_space | Grade × Living Area |
| grade_view | Grade × View interaction |
| sale_month | Month extracted from sale date |
| log_sqft_living | Log transformed living area |
| log_sqft_lot | Log transformed lot size |
| distance_to_seattle | Distance from Seattle city center |
| distance_to_bellevue | Distance from Bellevue |
| distance_to_redmond | Distance from Redmond (Microsoft HQ) |
| distance_to_airport | Distance from Seattle-Tacoma Airport |
| location_cluster | KMeans cluster based on latitude and longitude |

---

## 🌍 Geographic Feature Engineering

Location plays a major role in determining house prices.

Instead of relying solely on ZIP codes, additional location-aware features were engineered using geographical coordinates.

The project calculates the distance of every property from:

- Seattle
- Bellevue
- Redmond
- Seattle-Tacoma International Airport

The Haversine Formula was used to calculate accurate geographical distances between latitude and longitude coordinates.

In addition, KMeans Clustering groups nearby houses into location clusters, allowing the model to learn neighborhood-level pricing patterns.

---

# 🤖 Machine Learning Models

Several regression algorithms were trained and compared to identify the best-performing model.

| Model | Purpose |
|--------|---------|
| Linear Regression | Baseline Model |
| Decision Tree Regressor | Simple Non-linear Model |
| Random Forest Regressor | Ensemble Tree Model |
| XGBoost Regressor | Gradient Boosting |
| LightGBM Regressor | Gradient Boosting |
| Stacking Regressor | Ensemble of LightGBM + XGBoost with Ridge Meta Learner |

Each model was evaluated using the same train-test split and identical evaluation metrics to ensure a fair comparison.

---

# ⚙️ Hyperparameter Optimization

To improve model performance, extensive hyperparameter optimization was performed.

Two optimization approaches were implemented:

- RandomizedSearchCV
- Optuna (Bayesian Optimization)

## Optuna Optimization

The following models were optimized using Optuna:

- ✅ LightGBM
- ✅ XGBoost
- ✅ Stacking Regressor

### Optimization Settings

- 100 Optuna Trials for LightGBM
- 100 Optuna Trials for XGBoost
- 20 Optuna Trials for Stacking Regressor
- 5-Fold Cross Validation
- Bayesian Hyperparameter Search
- Automatic Saving of Best Parameters
- Automatic Reloading of Tuned Parameters

The tuning process minimizes the cross-validated Root Mean Squared Error (RMSE) to obtain the best-performing hyperparameter configuration.

---

# 🔍 Feature Selection

Recursive Feature Elimination (RFE) was performed to analyze feature importance and identify the most relevant predictors.

Although all selected engineered features were retained in the final pipeline, RFE provided valuable insight into feature contribution and model complexity.

---

# 📊 Cross Validation

To ensure robust model performance and reduce overfitting, 5-Fold Cross Validation was used throughout the project.

Benefits include:

- Better estimation of model generalization
- Reduced variance in evaluation
- Fair comparison between models
- Reliable hyperparameter optimization

---

# 📈 Model Evaluation Metrics

Models were evaluated using multiple regression metrics.

| Metric | Description |
|----------|-------------|
| MAE | Mean Absolute Error |
| RMSE | Root Mean Squared Error |
| MAPE | Mean Absolute Percentage Error |
| R² Score | Coefficient of Determination |

### Primary Optimization Metric


Root Mean Squared Error (RMSE)


RMSE was selected because it penalizes large prediction errors more heavily and is one of the most widely used metrics for house price prediction problems.

---