import time
from lightgbm import LGBMRegressor
from sklearn.model_selection import RandomizedSearchCV

from sklearn.ensemble import RandomForestRegressor

from xgboost import XGBRegressor


# ==========================================================
# RANDOM FOREST TUNING
# ==========================================================

def tune_random_forest(X_train, y_train):

    print("\n" + "=" * 50)
    print("TUNING RANDOM FOREST")
    print("=" * 50)

    param_grid = {

        "n_estimators": [100, 200, 300, 500],

        "max_depth": [10, 15, 20, 25, None],

        "min_samples_split": [2, 5, 10],

        "min_samples_leaf": [1, 2, 4],

        "max_features": ["sqrt", "log2"],

        "bootstrap": [True]

    }

    rf = RandomForestRegressor(random_state=42)

    search = RandomizedSearchCV(

        estimator=rf,

        param_distributions=param_grid,

        n_iter=20,

        cv=5,

        scoring="neg_root_mean_squared_error",

        random_state=42,

        n_jobs=-1,

        verbose=2

    )

    start = time.perf_counter()

    search.fit(X_train, y_train)

    end = time.perf_counter()

    print("\nBest Parameters")

    print(search.best_params_)

    print(f"\nBest RMSE : {-search.best_score_:.4f}")

    print(f"Training Time : {end-start:.2f} seconds")

    return (
    search.best_estimator_,
    search.best_params_,
    search.best_score_
)

# ==========================================================
# XGBOOST TUNING
# ==========================================================

def tune_xgboost(X_train, y_train):

    print("\n" + "=" * 50)
    print("TUNING XGBOOST")
    print("=" * 50)

    param_grid = {

        "n_estimators": [200,300,500],

        "max_depth": [4,5,6,7,8],

        "learning_rate": [0.01,0.03,0.05,0.1],

        "subsample": [0.6,0.8,1.0],

        "colsample_bytree": [0.6,0.8,1.0]

    }

    xgb = XGBRegressor(

        random_state=42,

        n_jobs=-1

    )


    search = RandomizedSearchCV(

        estimator=xgb,

        param_distributions=param_grid,

        n_iter=20,

        cv=5,

        scoring="neg_root_mean_squared_error",

        random_state=42,

        n_jobs=-1,

        verbose=2

    )


    start = time.perf_counter()

    search.fit(X_train, y_train)

    end = time.perf_counter()

    print("\nBest Parameters")

    print(search.best_params_)

    print(f"\nBest RMSE : {-search.best_score_:.4f}")

    print(f"Training Time : {end-start:.2f} seconds")

    return (
    search.best_estimator_,
    search.best_params_,
    search.best_score_
)
# ==========================================================
# LIGHTGBM TUNING
# ==========================================================

def tune_lightgbm(X_train, y_train):

    print("\n" + "=" * 50)
    print("TUNING LIGHTGBM")
    print("=" * 50)

    param_grid = {

        "n_estimators": [200, 300, 500, 700],

        "learning_rate": [0.01, 0.03, 0.05, 0.1],

        "max_depth": [4, 5, 6, 7, 8, -1],

        "num_leaves": [15, 31, 63, 127],

        "min_child_samples": [10, 20, 30, 50],

        "subsample": [0.6, 0.8, 1.0],

        "colsample_bytree": [0.6, 0.8, 1.0],

        "reg_alpha": [0, 0.1, 1],

        "reg_lambda": [0, 0.1, 1]

    }

    lgbm = LGBMRegressor(

        random_state=42,

        n_jobs=-1,

        verbose=-1

    )

    search = RandomizedSearchCV(

        estimator=lgbm,

        param_distributions=param_grid,

        n_iter=30,

        cv=5,

        scoring="neg_root_mean_squared_error",

        random_state=42,

        verbose=2,

        n_jobs=-1

    )

    start = time.perf_counter()

    search.fit(

        X_train,

        y_train

    )

    end = time.perf_counter()

    print("\nBest Parameters")

    print(search.best_params_)

    print(f"\nBest RMSE : {-search.best_score_:.4f}")

    print(f"Training Time : {end-start:.2f} seconds")

    return (

        search.best_estimator_,

        search.best_params_,

        search.best_score_

    )
