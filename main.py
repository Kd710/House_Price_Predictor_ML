from src.ingestion import load_data
from src.validation import validate_data
from src.preprocessing import preprocess_data
from src.eda import run_eda
from src.feature_engineering import engineer_features
from src.train import prepare_data
from src.models import train_all_models
from src.evaluation import evaluate_all_models
from src.mlflow_utils import log_models_to_mlflow
from src.model_saver import save_best_model
from src.feature_importance import save_feature_importance
from src.shap_analysis import generate_shap_summary
from src.hyperparameter_tuning import tune_lightgbm
from src.feature_selection import perform_rfe
from src.cross_validation import evaluate_cross_validation
from src.optuna_tuning import tune_lightgbm_optuna
from pathlib import Path

# ==========================================================
# SETTINGS
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "kc_house_data.csv"

# ==========================================================
# DATA INGESTION
# ==========================================================

df = load_data(DATA_PATH)

# ==========================================================
# DATA VALIDATION
# ==========================================================

df = validate_data(df)

# ==========================================================
# DATA PREPROCESSING
# ==========================================================

df = preprocess_data(df)

# ==========================================================
# EDA
# ==========================================================

df = run_eda(df)

# ==========================================================
# FEATURE ENGINEERING
# ==========================================================

df = engineer_features(df)

# ==========================================================
# TRAIN / TEST SPLIT
# ==========================================================

X_train, X_test, y_train, y_test, preprocessor = prepare_data(df)

# ==========================================================
# FEATURE SELECTION (ANALYSIS ONLY)
# ==========================================================

selected_features = perform_rfe(
    X_train,
    y_train
)

# ==========================================================
# LIGHTGBM TUNING
# ==========================================================

#best_lgbm_model, best_lgbm_params, best_cv_score = tune_lightgbm(
 #   X_train,
  #  y_train
#)
best_lgbm_model, best_lgbm_params, best_cv_score = tune_lightgbm_optuna(
    X_train,
    y_train,
    n_trials=100
)

print("\nBest LightGBM Parameters")
print(best_lgbm_params)

# ==========================================================
# MODEL TRAINING
# ==========================================================

models = train_all_models(
    X_train,
    X_test,
    y_train,
    preprocessor,
    tuned_lgbm_model=best_lgbm_model
)

# ==========================================================
# MODEL EVALUATION
# ==========================================================

results_df, best_rmse_model, best_mape_model = evaluate_all_models(
    models,
    y_test
)

# ==========================================================
# FEATURE IMPORTANCE
# ==========================================================

save_feature_importance(
    models,
    X_train
)

# ==========================================================
# SAVE MODEL
# ==========================================================

save_best_model(
    models,
    best_rmse_model,
    preprocessor
)

# ==========================================================
# SHAP
# ==========================================================

generate_shap_summary(
    models[best_rmse_model]["model"],
    X_train,
    X_test
)

# ==========================================================
# MLFLOW
# ==========================================================

log_models_to_mlflow(
    models,
    results_df,
    best_rmse_model,
    best_mape_model,
    X_train,
    X_test
)

# ==========================================================
# FINAL SUMMARY
# ==========================================================

print("\n" + "=" * 60)
print("PROJECT SUMMARY")
print("=" * 60)

print(f"Best RMSE Model : {best_rmse_model}")
print(f"Best MAPE Model : {best_mape_model}")

print("\nResults saved to:")
print("   outputs/")
print("   saved_models/")
print("   mlruns/")

print("\nHouse Price Prediction Pipeline Completed Successfully!")