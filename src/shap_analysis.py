import os
import shap
import matplotlib.pyplot as plt


# ==========================================================
# CREATE OUTPUT FOLDER
# ==========================================================

os.makedirs("outputs/shap", exist_ok=True)


# ==========================================================
# SHAP ANALYSIS
# ==========================================================

def generate_shap_summary(
    model_name,
    model,
    X_train,
    X_test
):

    print("\n" + "=" * 50)
    print("SHAP ANALYSIS")
    print("=" * 50)
    # ======================================================
    # SKIP STACKING MODEL
    # ======================================================

    if model_name == "Stacking":

        print("Skipping SHAP for Stacking model.")

        return

    # ======================================================
    # SAMPLE TEST DATA
    # ======================================================

    sample_size = min(1000, len(X_test))

    X_sample = X_test.sample(

        sample_size,

        random_state=42

    )

    # ======================================================
    # CREATE SHAP EXPLAINER
    # ======================================================

    explainer = shap.Explainer(

        model,

        X_train

    )

    # ======================================================
    # COMPUTE SHAP VALUES
    # ======================================================

    shap_values = explainer(

        X_sample

    )

    # ======================================================
    # SUMMARY PLOT
    # ======================================================

    plt.figure(figsize=(10, 6))

    shap.summary_plot(

        shap_values,

        X_sample,

        show=False

    )

    plt.tight_layout()

    plt.savefig(

        "outputs/shap/shap_summary.png",

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()

    print("✓ SHAP Summary Plot Saved")

    # ======================================================
    # FEATURE IMPORTANCE BAR
    # ======================================================

    plt.figure(figsize=(10, 6))

    shap.plots.bar(

        shap_values,

        show=False

    )

    plt.tight_layout()

    plt.savefig(

        "outputs/shap/shap_feature_importance.png",

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()

    print("✓ SHAP Feature Importance Plot Saved")

    print("\nSHAP Analysis Completed!")