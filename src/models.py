import time
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from src.stacking import train_stacking_model
# ==========================================================
# LINEAR REGRESSION
# ==========================================================

def train_linear_regression(X_train, X_test, y_train, preprocessor):

    print("\nTraining Linear Regression...")

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", LinearRegression())
    ])

    start = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start

    predictions = np.expm1(model.predict(X_test))

    print("\nLinear Regression")
    print("First 5 predictions:")
    print(predictions[:5])
    print("Prediction mean:", predictions.mean())
    print("Prediction std :", predictions.std())

    return model, predictions, training_time


# ==========================================================
# DECISION TREE
# ==========================================================

def train_decision_tree(X_train, X_test, y_train):

    print("Training Decision Tree...")

    model = DecisionTreeRegressor(
        max_depth=10,
        random_state=42
    )

    start = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start

    predictions = np.expm1(model.predict(X_test))

    return model, predictions, training_time


# ==========================================================
# RANDOM FOREST
# ==========================================================

def train_random_forest(X_train, X_test, y_train):

    print("Training Random Forest...")

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        bootstrap=True,
        random_state=42,
        n_jobs=-1
    )

    start = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start

    predictions = np.expm1(model.predict(X_test))

    return model, predictions, training_time


# ==========================================================
# XGBOOST
# ==========================================================

def train_xgboost(
    X_train,
    X_test,
    y_train,
    tuned_model=None
):

    print("Training XGBoost...")
    if tuned_model is None:
        model = XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1
        )
    else:
        print("Using Tuned XGBoost Model..")
        model = tuned_model

    start = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start

    predictions = np.expm1(model.predict(X_test))

    return model, predictions, training_time


# ==========================================================
# LIGHTGBM
# ==========================================================

def train_lightgbm(

    X_train,

    X_test,

    y_train,

    tuned_model=None

):

    if tuned_model is None:

        model = LGBMRegressor(

            n_estimators=300,

            learning_rate=0.05,

            max_depth=6,

            subsample=0.8,

            colsample_bytree=0.8,

            random_state=42,

            n_jobs=-1,

            verbose=-1

        )

    else:

        print("Using Tuned LightGBM Model...")

        model = tuned_model

    start = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start

    predictions = np.expm1(model.predict(X_test))
    print("\nLightGBM")
    print("First 5 predictions:")
    print(predictions[:5])
    print("Prediction mean:", predictions.mean())
    print("Prediction std :", predictions.std())

    return model, predictions, training_time

# ==========================================================
# TRAIN ALL MODELS
# ==========================================================

def train_all_models(
    X_train,
    X_test,
    y_train,
    preprocessor,
    tuned_lgbm_model=None,
    tuned_xgb_model=None,
    tuned_stack_model=None,
    lgbm_params=None,
    xgb_params=None,
    stack_params=None
):

    models = {}

    # ======================================================
    # LINEAR REGRESSION
    # ======================================================

    model, preds, train_time = train_linear_regression(
        X_train,
        X_test,
        y_train,
        preprocessor
    )

    models["Linear Regression"] = {
        "model": model,
        "predictions": preds,
        "training_time": train_time,
        "params": {
            "model": "LinearRegression"
        }
    }

    # ======================================================
    # DECISION TREE
    # ======================================================

    model, preds, train_time = train_decision_tree(
        X_train,
        X_test,
        y_train
    )

    models["Decision Tree"] = {
        "model": model,
        "predictions": preds,
        "training_time": train_time,
        "params": {
            "max_depth": 10,
            "random_state": 42
        }
    }

    # ======================================================
    # RANDOM FOREST
    # ======================================================

    model, preds, train_time = train_random_forest(
        X_train,
        X_test,
        y_train
    )

    models["Random Forest"] = {
        "model": model,
        "predictions": preds,
        "training_time": train_time,
        "params": {
            "n_estimators": 300,
            "max_depth": 20,
            "min_samples_split": 5,
            "min_samples_leaf": 2,
            "max_features": "sqrt",
            "bootstrap": True,
            "random_state": 42,
            "n_jobs": -1
        }
    }

    # ======================================================
    # XGBOOST
    # ======================================================

    model, preds, train_time = train_xgboost(
    X_train,
    X_test,
    y_train,
    tuned_model=tuned_xgb_model
)

    models["XGBoost"] = {
        "model": model,
        "predictions": preds,
        "training_time": train_time,
        "params": xgb_params if xgb_params is not None else {

    "n_estimators": 300,
    "learning_rate": 0.05,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": -1

}
    }

    # ======================================================
    # LIGHTGBM
    # ======================================================

    model, preds, train_time = train_lightgbm(
        X_train,
        X_test,
        y_train,
        tuned_model=tuned_lgbm_model
    )

    models["LightGBM"] = {
        "model": model,
        "predictions": preds,
        "training_time": train_time,
        "params": lgbm_params if lgbm_params is not None else {

    "n_estimators": 300,
    "learning_rate": 0.05,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": -1

}
    }

   
    # ======================================================
    # STACKING
    # ======================================================

    if tuned_stack_model is not None:

        print("Using Tuned Stacking Model...")

        start = time.perf_counter()

        model = tuned_stack_model

        predictions = np.expm1(
            model.predict(X_test)
        )

        training_time = time.perf_counter() - start

    else:

        start = time.perf_counter()

        model, predictions = train_stacking_model(

            X_train,

            X_test,

            y_train,

            lgbm_params,

            xgb_params

        )

        training_time = time.perf_counter() - start


    models["Stacking"] = {

        "model": model,

        "predictions": predictions,

        "training_time": training_time,

        "params": stack_params if stack_params is not None else {

            "base_models": "LightGBM + XGBoost",

            "meta_model": "Ridge",

            "cv": 5

        }

    }
    print("\nAll Models Trained Successfully!")


    return models
