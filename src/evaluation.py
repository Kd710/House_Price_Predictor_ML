import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error
)


# ==========================================================
# CREATE OUTPUT FOLDER
# ==========================================================

os.makedirs("outputs", exist_ok=True)


# ==========================================================
# EVALUATE SINGLE MODEL
# ==========================================================

def evaluate_model(

    model_name,

    y_test,

    predictions

):

    actual_prices = np.expm1(y_test)

    mae = mean_absolute_error(

        actual_prices,

        predictions

    )

    rmse = np.sqrt(

        mean_squared_error(

            actual_prices,

            predictions

        )

    )

    r2 = r2_score(

        actual_prices,

        predictions

    )

    mape = mean_absolute_percentage_error(

        actual_prices,

        predictions

    ) * 100

    print("\n" + "=" * 50)

    print(model_name)

    print("=" * 50)

    print(f"MAE  : {mae:.2f}")

    print(f"RMSE : {rmse:.2f}")

    print(f"MAPE : {mape:.2f}%")

    print(f"R²   : {r2:.4f}")

    return {

        "Model": model_name,

        "MAE": mae,

        "RMSE": rmse,

        "MAPE": mape,

        "R2": r2

    }


# ==========================================================
# WORST PREDICTIONS
# ==========================================================

def worst_predictions(

    model_name,

    y_test,

    predictions

):

    actual_prices = np.expm1(y_test)

    errors = np.abs(

        actual_prices -

        predictions

    )

    error_df = pd.DataFrame({

        "Actual Price": actual_prices,

        "Predicted Price": predictions,

        "Absolute Error": errors

    })

    error_df = error_df.sort_values(

        by="Absolute Error",

        ascending=False

    )

    error_df.head(10).to_csv(

        f"outputs/{model_name}_WorstPredictions.csv",

        index=False

    )

    return error_df.head(10)


# ==========================================================
# EVALUATE ALL MODELS
# ==========================================================

def evaluate_all_models(

    models,

    y_test

):

    print("\n" + "=" * 50)

    print("MODEL EVALUATION")

    print("=" * 50)

    results = []

    for model_name in models:

        predictions = models[model_name]["predictions"]

        metrics = evaluate_model(

            model_name,

            y_test,

            predictions

        )

        results.append(metrics)

        worst_predictions(

            model_name,

            y_test,

            predictions

        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(

        by="RMSE",

        ascending=True

    )

    results_df.to_csv(

        "outputs/Model_Comparison.csv",

        index=False

    )

    print("\n" + "=" * 50)

    print("MODEL COMPARISON")

    print("=" * 50)

    print(results_df)

    # ==========================================================
# BEST RMSE MODEL
# ==========================================================

    best_rmse_model = results_df.loc[

        results_df["RMSE"].idxmin(),

        "Model"

    ]

    # ==========================================================
    # BEST MAPE MODEL
    # ==========================================================

    best_mape_model = results_df.loc[

        results_df["MAPE"].idxmin(),

        "Model"

    ]

    print(f"\nBest RMSE Model : {best_rmse_model}")

    print(f"Best MAPE Model : {best_mape_model}")

    return (

        results_df,

        best_rmse_model,

        best_mape_model
        
        )