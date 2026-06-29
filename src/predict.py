import joblib # pyright: ignore[reportMissingImports]
import pandas as pd # pyright: ignore[reportMissingModuleSource]
from pathlib import Path


# ==========================================================
# PATHS
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "saved_models" / "best_model.pkl"

PREPROCESSOR_PATH = BASE_DIR / "saved_models" / "preprocessor.pkl"


# ==========================================================
# LOAD MODEL
# ==========================================================

def load_model():

    model = joblib.load(MODEL_PATH)

    print("Best model loaded successfully!")

    return model


# ==========================================================
# PREDICT HOUSE PRICE
# ==========================================================

def predict_house_price(model, house_data):

    df = pd.DataFrame([house_data])

    prediction = model.predict(df)[0]

    prediction = float(prediction)

    print("\nPredicted House Price")

    print("=" * 40)

    print(f"${prediction:,.2f}")

    return prediction


# ==========================================================
# SAMPLE PREDICTION
# ==========================================================

if __name__ == "__main__":

    model = load_model()

    sample_house = {

        "house_age": 20,

        "bedrooms": 4,

        "bathrooms": 3,

        "sqft_living": 2500,

        "sqft_lot": 5000,

        "floors": 2,

        "waterfront": 0,

        "view": 2,

        "condition": 4,

        "grade": 8,

        "sqft_above": 2200,

        "sqft_basement": 300,

        "yr_built": 2006,

        "yr_renovated": 0,

        "lat": 47.60,

        "long": -122.33,

        "location_cluster": 4,

        "sqft_living15": 2400,

        "sqft_lot15": 5200,

        "total_rooms": 7,

        "living_lot_ratio": 0.50,

        "is_renovated": 0,

        "luxury_score": 10,

        "basement_ratio": 0.12,

        "quality_space": 20000,

        "distance_to_seattle": 4.5,

        "distance_to_bellevue": 12.0,

        "distance_to_redmond": 20.5,

        "distance_to_airport": 18.3,

        "cluster_mean_price": 720000,

        "zipcode": 98103,

        "date": "2015-05-01"

    }

    predict_house_price(

        model,

        sample_house

    )