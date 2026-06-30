import os
import json
import optuna
import pandas as pd

from xgboost import XGBRegressor

from sklearn.model_selection import KFold, cross_val_score


# ==========================================================
# CREATE OUTPUT FOLDER
# ==========================================================

os.makedirs("outputs", exist_ok=True)


# ==========================================================
# OPTUNA OBJECTIVE
# ==========================================================

def objective(
    trial,
    X_train,
    y_train,
    random_state
):

    params = {

        "n_estimators": trial.suggest_int(
            "n_estimators",
            100,
            1000
        ),

        "learning_rate": trial.suggest_float(
            "learning_rate",
            0.01,
            0.3,
            log=True
        ),

        "max_depth": trial.suggest_int(
            "max_depth",
            3,
            12
        ),

        "min_child_weight": trial.suggest_int(
            "min_child_weight",
            1,
            10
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

        "gamma": trial.suggest_float(
            "gamma",
            0,
            5
        ),

        "reg_alpha": trial.suggest_float(
            "reg_alpha",
            0,
            5
        ),

        "reg_lambda": trial.suggest_float(
            "reg_lambda",
            0,
            5
        ),

        "random_state": random_state,

        "n_jobs": -1,

        "verbosity": 0

    }

    model = XGBRegressor(**params)

    cv = KFold(

        n_splits=5,

        shuffle=True,

        random_state=random_state

    )

    scores = cross_val_score(

        model,

        X_train,

        y_train,

        scoring="neg_root_mean_squared_error",

        cv=cv,

        n_jobs=-1

    )

    return -scores.mean()


# ==========================================================
# XGBOOST OPTUNA
# ==========================================================

def tune_xgboost_optuna(
    X_train,
    y_train,
    n_trials=100,
    random_state=42,
    force_tune=False
):

    print("\n" + "=" * 60)
    print("OPTUNA XGBOOST TUNING")
    print("=" * 60)
    # ==========================================================
    # LOAD SAVED PARAMETERS IF AVAILABLE
    # ==========================================================

    if (
        os.path.exists("outputs/xgb_optuna_best_params.json")
        and not force_tune
    ):

        print("\nLoading saved XGBoost parameters...")

        with open("outputs/xgb_optuna_best_params.json", "r") as f:
            best_params = json.load(f)

        best_model = XGBRegressor(
            **best_params,
            random_state=random_state,
            n_jobs=-1,
            verbosity=0
        )

        best_model.fit(X_train, y_train)

        print("✓ Saved parameters loaded successfully!")

        return (
            best_model,
            best_params,
            None
        )

    study = optuna.create_study(

        direction="minimize"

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

    best_params = study.best_params

    best_score = study.best_value

    print("\nBest RMSE:", best_score)

    print("\nBest Parameters:")

    print(best_params)

    best_model = XGBRegressor(

        **best_params,

        random_state=random_state,

        n_jobs=-1,

        verbosity=0

    )

    best_model.fit(

        X_train,

        y_train

    )

    with open(

        "outputs/xgb_optuna_best_params.json",

        "w"

    ) as f:

        json.dump(

            best_params,

            f,

            indent=4

        )

    trials_df = study.trials_dataframe()

    trials_df.to_csv(

        "outputs/xgb_optuna_trials.csv",

        index=False

    )

    print("\n✓ Parameters saved")

    print("✓ Trials saved")

    return (

        best_model,

        best_params,

        best_score

    )