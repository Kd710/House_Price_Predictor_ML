import os
import json
import optuna
import numpy as np

from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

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
    lgbm_params,
    xgb_params,
    random_state
):

    alpha = trial.suggest_float(
        "alpha",
        1e-3,
        100,
        log=True
    )

    lgbm = LGBMRegressor(**lgbm_params)

    xgb = XGBRegressor(**xgb_params)

    stack_model = StackingRegressor(

        estimators=[
            ("lgbm", lgbm),
            ("xgb", xgb)
        ],

        final_estimator=Ridge(alpha=alpha),

        passthrough=True,

        cv=5,

        n_jobs=-1

    )

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=random_state
    )

    scores = cross_val_score(

        stack_model,

        X_train,

        y_train,

        scoring="neg_root_mean_squared_error",

        cv=cv,

        n_jobs=-1

    )

    return -scores.mean()


# ==========================================================
# STACKING OPTUNA
# ==========================================================

def tune_stacking_optuna(

    X_train,

    y_train,

    lgbm_params,

    xgb_params,

    n_trials=20,

    random_state=42,

    force_tune=False

):

    print("\n" + "=" * 60)
    print("OPTUNA STACKING OPTIMIZATION")
    print("=" * 60)

    # ======================================================
    # LOAD SAVED PARAMETERS
    # ======================================================

    if (
        os.path.exists("outputs/stacking_best_params.json")
        and not force_tune
    ):

        print("\nLoading saved stacking parameters...")

        with open(
            "outputs/stacking_best_params.json",
            "r"
        ) as f:

            best_params = json.load(f)

        lgbm = LGBMRegressor(**lgbm_params)

        xgb = XGBRegressor(**xgb_params)

        best_model = StackingRegressor(

            estimators=[
                ("lgbm", lgbm),
                ("xgb", xgb)
            ],

            final_estimator=Ridge(
                alpha=best_params["alpha"]
            ),

            passthrough=True,

            cv=5,

            n_jobs=-1

        )

        best_model.fit(
            X_train,
            y_train
        )

        print("✓ Saved stacking parameters loaded!")

        return (
            best_model,
            best_params,
            None
        )

    # ======================================================
    # OPTUNA
    # ======================================================

    study = optuna.create_study(
        direction="minimize",
        study_name="Stacking_Optimization"
    )

    study.optimize(

        lambda trial: objective(
            trial,
            X_train,
            y_train,
            lgbm_params,
            xgb_params,
            random_state
        ),

        n_trials=n_trials,

        show_progress_bar=True

    )

    # ======================================================
    # BEST PARAMETERS
    # ======================================================

    best_params = study.best_params

    best_score = study.best_value

    print("\nBest RMSE :", best_score)

    print("\nBest Parameters")

    print(best_params)

    # ======================================================
    # BUILD FINAL MODEL
    # ======================================================

    lgbm = LGBMRegressor(**lgbm_params)

    xgb = XGBRegressor(**xgb_params)

    best_model = StackingRegressor(

        estimators=[
            ("lgbm", lgbm),
            ("xgb", xgb)
        ],

        final_estimator=Ridge(
            alpha=best_params["alpha"]
        ),

        passthrough=True,

        cv=5,

        n_jobs=-1

    )

    best_model.fit(
        X_train,
        y_train
    )

    # ======================================================
    # SAVE PARAMETERS
    # ======================================================

    with open(
        "outputs/stacking_best_params.json",
        "w"
    ) as f:

        json.dump(
            best_params,
            f,
            indent=4
        )

    # ======================================================
    # SAVE TRIALS
    # ======================================================

    study.trials_dataframe().to_csv(
        "outputs/stacking_optuna_trials.csv",
        index=False
    )

    print("\n✓ Parameters saved")
    print("✓ Trials saved")

    return (

        best_model,

        best_params,

        best_score

    )