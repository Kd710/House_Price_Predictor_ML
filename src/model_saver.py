import os
import joblib


# ==========================================================
# SAVE BEST MODEL
# ==========================================================

def save_best_model(

    models,

    best_model_name,

    preprocessor=None

):

    print("\n" + "=" * 50)
    print("SAVING MODEL")
    print("=" * 50)

    os.makedirs("saved_models", exist_ok=True)

    model = models[best_model_name]["model"]

    model_path = os.path.join(

        "saved_models",

        "best_model.pkl"

    )

    joblib.dump(

        model,

        model_path

    )

    print(f"Model saved to : {model_path}")

    if preprocessor is not None:

        preprocessor_path = os.path.join(

            "saved_models",

            "preprocessor.pkl"

        )

        joblib.dump(

            preprocessor,

            preprocessor_path

        )

        print(f"Preprocessor saved to : {preprocessor_path}")