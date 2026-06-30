import os
import mlflow
import mlflow.sklearn
import mlflow.xgboost


# ==========================================================
# CREATE EXPERIMENT
# ==========================================================

mlflow.set_experiment("House Price Prediction")


# ==========================================================
# LOG ALL MODELS
# ==========================================================

def log_models_to_mlflow(

    models,

    results_df,

    best_rmse_model,

    best_mape_model,

    X_train,

    X_test

):

    print("\n" + "=" * 50)
    print("MLFLOW LOGGING")
    print("=" * 50)

    for model_name in models:

        with mlflow.start_run(run_name=model_name):

            # ==========================================
            # PARAMETERS
            # ==========================================

            mlflow.log_params(

                models[model_name]["params"]

            )

            mlflow.log_param(

                "train_samples",

                len(X_train)

            )

            mlflow.log_param(

                "test_samples",

                len(X_test)

            )

            mlflow.log_param(

                "num_features",

                X_train.shape[1]

            )

            # ==========================================
            # METRICS
            # ==========================================

            row = results_df.loc[
                results_df["Model"] == model_name
            ].iloc[0]

            mlflow.log_metric(

                "MAE",

                float(row["MAE"])

            )

            mlflow.log_metric(

                "RMSE",

                float(row["RMSE"])

            )

            mlflow.log_metric(

                "MAPE",

                float(row["MAPE"])

            )

            mlflow.log_metric(

                "R2",

                float(row["R2"])

            )
            training_time = models[model_name].get("training_time")

            if training_time is not None:

                mlflow.log_metric(

                    "Training_Time_Seconds",

                    float(training_time)

                )

            # ==========================================
            # MODEL
            # ==========================================

            model = models[model_name]["model"]

            print(f"Logging model: {model_name}")

            if model_name == "XGBoost":

                mlflow.xgboost.log_model(

                    xgb_model=model,

                    name="model"

                )

            else:

                mlflow.sklearn.log_model(

                    sk_model=model,

                    name="model",

                    skops_trusted_types=[

    "lightgbm.sklearn.LGBMRegressor",

    "lightgbm.basic.Booster",

    "xgboost.sklearn.XGBRegressor",

    "xgboost.core.Booster",

    "sklearn.utils._bunch.Bunch",

    "collections.OrderedDict"

]

                )

            # ==========================================
            # ARTIFACTS
            # ==========================================

            if os.path.exists(

                "outputs/Model_Comparison.csv"

            ):

                mlflow.log_artifact(

                    "outputs/Model_Comparison.csv"

                )

            worst_file = (

                f"outputs/{model_name}_WorstPredictions.csv"

            )

            if os.path.exists(

                worst_file

            ):

                mlflow.log_artifact(

                    worst_file

                )

            # ==========================================
            # TAGS
            # ==========================================

            mlflow.set_tag(

                "Project",

                "House Price Prediction"

            )
            mlflow.set_tag(

    "Framework",

    "Scikit-Learn"

)
            mlflow.set_tag(

    "Optimization",

    "Optuna"

)


            mlflow.set_tag(

                "Author",

                "Kushagra Dev"

            )

            mlflow.set_tag(

                "Best_RMSE_Model",

                best_rmse_model

            )

            mlflow.set_tag(

                "Best_MAPE_Model",

                best_mape_model

            )

            print(

                f"{model_name} logged successfully."

            )

    print("\nMLflow Logging Complete!")