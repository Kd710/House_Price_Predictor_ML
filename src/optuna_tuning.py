import json
import os

import numpy as np
import optuna
import pandas as pd

from lightgbm import LGBMRegressor

from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import mean_squared_error, make_scorer


# ==========================================================
# OUTPUT FOLDER
# ==========================================================

os.makedirs("outputs", exist_ok=True)


# ==========================================================
# RMSE SCORER
# ==========================================================

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


rmse_scorer = make_scorer(
    rmse,
    greater_is_better=False
)


# ==========================================================
# OPTUNA TUNING
# ==========================================================

def tune_lightgbm_optuna(
    X_train,
    y_train,
    n_trials=50,
    random_state=42,
    force_tune=False
):

    print("\n" + "=" * 60)
    print("OPTUNA LIGHTGBM OPTIMIZATION")
    print("=" * 60)
    # ==========================================================
    # LOAD SAVED PARAMETERS IF AVAILABLE
    # ==========================================================

    if (
    os.path.exists("outputs/optuna_best_params.json")
    and not force_tune
):

        print("\nLoading saved LightGBM parameters...")

        with open("outputs/optuna_best_params.json", "r") as f:
            best_params = json.load(f)

        best_model = LGBMRegressor(**best_params)

        best_model.fit(X_train, y_train)

        print("✓ Saved parameters loaded successfully!")

        return (
            best_model,
            best_params,
            None
        )
    

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=random_state
    )

    # ------------------------------------------------------

    def objective(
    trial,
    X_train,
    y_train,
    random_state
):

        params = {

            "n_estimators": trial.suggest_int(
                "n_estimators",
                200,
                1000
            ),

            "learning_rate": trial.suggest_float(
                "learning_rate",
                0.01,
                0.20,
                log=True
            ),

            "num_leaves": trial.suggest_int(
                "num_leaves",
                20,
                200
            ),

            "max_depth": trial.suggest_int(
                "max_depth",
                3,
                15
            ),

            "min_child_samples": trial.suggest_int(
                "min_child_samples",
                5,
                100
            ),

            "subsample": trial.suggest_float(
                "subsample",
                0.5,
                1.0
            ),

            "colsample_bytree": trial.suggest_float(
                "colsample_bytree",
                0.5,
                1.0
            ),

            "reg_alpha": trial.suggest_float(
                "reg_alpha",
                0.0,
                10.0
            ),

            "reg_lambda": trial.suggest_float(
                "reg_lambda",
                0.0,
                10.0
            ),

            "random_state": random_state,

            "n_jobs": -1,

            "verbose": -1

        }

        model = LGBMRegressor(**params)

        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=rmse_scorer,
            n_jobs=-1
        )

        return -scores.mean()

    # ------------------------------------------------------

    study = optuna.create_study(
        direction="minimize",
        study_name="LightGBM_Optimization"
    )

    study.optimize(

        lambda trial: objective(
            trial,
            X_train,
            y_train,
            random_state
        ),

        n_trials=n_trials,

        show_progress_bar=True

    )

    # ------------------------------------------------------

    best_params = study.best_params

    best_params.update({

        "random_state": random_state,

        "n_jobs": -1,

        "verbose": -1

    })

    best_model = LGBMRegressor(
        **best_params
    )

    best_model.fit(
        X_train,
        y_train
    )

    # ------------------------------------------------------
    # SAVE BEST PARAMETERS
    # ------------------------------------------------------

    with open(
        "outputs/optuna_best_params.json",
        "w"
    ) as f:

        json.dump(
            best_params,
            f,
            indent=4
        )

    # ------------------------------------------------------
    # SAVE TRIALS
    # ------------------------------------------------------

    study.trials_dataframe().to_csv(
        "outputs/optuna_trials.csv",
        index=False
    )

    # ------------------------------------------------------

    print("\nOptimization Complete!")

    print(f"\nBest RMSE : {study.best_value:.4f}")

    print("\nBest Parameters:\n")

    for key, value in best_params.items():

        print(f"{key}: {value}")

    return (

        best_model,

        best_params,

        study.best_value

    )