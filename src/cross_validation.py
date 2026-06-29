import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.model_selection import KFold, cross_validate
from sklearn.metrics import (
    make_scorer,
    mean_squared_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score
)


# ==========================================================
# CUSTOM SCORERS
# ==========================================================

def rmse_score(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


rmse_scorer = make_scorer(
    rmse_score,
    greater_is_better=False
)

mae_scorer = make_scorer(
    mean_absolute_error,
    greater_is_better=False
)

mape_scorer = make_scorer(
    mean_absolute_percentage_error,
    greater_is_better=False
)

r2_scorer = make_scorer(
    r2_score
)


# ==========================================================
# CROSS VALIDATION
# ==========================================================

def evaluate_cross_validation(
    models,
    X_train,
    y_train,
    cv=5,
    random_state=42
):
    """
    Performs K-Fold Cross Validation for every trained model.

    Parameters
    ----------
    models : dict
        Dictionary returned from train_all_models()

    X_train : DataFrame

    y_train : Series

    cv : int
        Number of folds

    random_state : int

    Returns
    -------
    DataFrame
        Cross-validation metrics
    """

    print("\n" + "=" * 60)
    print("CROSS VALIDATION")
    print("=" * 60)

    kfold = KFold(
        n_splits=cv,
        shuffle=True,
        random_state=random_state
    )

    results = []

    for model_name, model_info in models.items():

        model = model_info["model"]

        scores = cross_validate(
            estimator=model,
            X=X_train,
            y=y_train,
            cv=kfold,
            scoring={
                "rmse": rmse_scorer,
                "mae": mae_scorer,
                "mape": mape_scorer,
                "r2": r2_scorer
            },
            n_jobs=-1
        )

        results.append({
            "Model": model_name,
            "CV RMSE": -scores["test_rmse"].mean(),
            "CV RMSE Std": scores["test_rmse"].std(),
            "CV MAE": -scores["test_mae"].mean(),
            "CV MAPE": (-scores["test_mape"].mean()) * 100,
            "CV R2": scores["test_r2"].mean()
        })

    results_df = (
        pd.DataFrame(results)
        .sort_values("CV RMSE")
        .reset_index(drop=True)
    )

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    results_df.to_csv(
        output_dir / "cross_validation_results.csv",
        index=False
    )

    print(results_df)

    print("\nCross-validation results saved to:")
    print("outputs/cross_validation_results.csv")

    return results_df