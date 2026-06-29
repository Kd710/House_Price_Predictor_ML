import os
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================================
# FEATURE IMPORTANCE
# ==========================================================

def save_feature_importance(

    models,

    X_train

):

    print("\n" + "=" * 50)
    print("FEATURE IMPORTANCE")
    print("=" * 50)

    os.makedirs("outputs", exist_ok=True)

    feature_names = X_train.columns.tolist()

    for model_name in ["Random Forest", "XGBoost"]:

        model = models[model_name]["model"]

        importances = model.feature_importances_

        importance_df = pd.DataFrame({

            "Feature": feature_names,

            "Importance": importances

        })

        importance_df = importance_df.sort_values(

            by="Importance",

            ascending=False

        )

        # Save CSV

        csv_path = f"outputs/{model_name}_FeatureImportance.csv"

        importance_df.to_csv(

            csv_path,

            index=False

        )

        # Plot

        plt.figure(figsize=(10,6))

        plt.barh(

            importance_df["Feature"],

            importance_df["Importance"]

        )

        plt.gca().invert_yaxis()

        plt.title(f"{model_name} Feature Importance")

        plt.tight_layout()

        plt.savefig(

            f"outputs/{model_name}_FeatureImportance.png"

        )

        plt.close()

        print(f"{model_name} Feature Importance Saved")