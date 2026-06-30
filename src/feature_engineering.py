import os
import joblib
import pandas as pd
from math import radians, sin, cos, sqrt, atan2
from sklearn.cluster import KMeans
import joblib
import os
import numpy as np


# ==========================================================
# HAVERSINE DISTANCE FUNCTION
# ==========================================================

def haversine(lat1, lon1, lat2, lon2):
    """
    Calculate distance between two latitude/longitude points.
    Distance returned in kilometers.
    """

    R = 6371

    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)

    a = (
        sin(dlat / 2) ** 2
        + cos(radians(lat1))
        * cos(radians(lat2))
        * sin(dlon / 2) ** 2
    )

    c = 2 * atan2(sqrt(a), sqrt(1 - a))

    return R * c


# ==========================================================
# BASIC FEATURES
# ==========================================================

# ==========================================================
# BASIC FEATURES
# ==========================================================

def create_basic_features(df):

    current_year = pd.Timestamp.now().year

    # House Age
    df["house_age"] = (
        current_year
        - df["yr_built"]
    )
    # ==========================================================
    # SALE MONTH
    # ==========================================================

    df["sale_month"] = df["date"].dt.month
    # Log transformation of living area
    df["log_sqft_living"] = np.log1p(df["sqft_living"])
    df["log_sqft_lot"] = np.log1p(df["sqft_lot"])

    # Total Rooms
    df["total_rooms"] = (
        df["bedrooms"]
        + df["bathrooms"]
    )

    # Bathroom / Bedroom Ratio
    df["bathroom_bedroom_ratio"] = (
        df["bathrooms"]
        / (df["bedrooms"] + 1)
    )

    # Living Area / Lot Size Ratio
    df["living_lot_ratio"] = (
        df["sqft_living"]
        / (df["sqft_lot"] + 1)
    )

    # Renovation Flag
    df["is_renovated"] = (
        df["yr_renovated"] > 0
    ).astype(int)

    # Luxury Score
    df["luxury_score"] = (
        df["grade"]
        + df["view"]
        + df["waterfront"]
    )

    # Basement Ratio
    df["basement_ratio"] = (
        df["sqft_basement"]
        / (df["sqft_living"] + 1)
    )

    # Quality Space
    df["quality_space"] = (
        df["grade"]
        * df["sqft_living"]
    )
    df["grade_view"] = (df["grade"]*df["view"])
    return df

# ==========================================================
# DISTANCE FEATURES
# ==========================================================

def create_distance_features(df):

    # Seattle
    SEATTLE_LAT = 47.6062
    SEATTLE_LON = -122.3321

    df["distance_to_seattle"] = df.apply(
        lambda x: haversine(
            x["lat"],
            x["long"],
            SEATTLE_LAT,
            SEATTLE_LON
        ),
        axis=1
    )

    # Bellevue

    BELLEVUE_LAT = 47.6101
    BELLEVUE_LON = -122.2015

    df["distance_to_bellevue"] = df.apply(
        lambda x: haversine(
            x["lat"],
            x["long"],
            BELLEVUE_LAT,
            BELLEVUE_LON
        ),
        axis=1
    )

    # Redmond (Microsoft HQ)

    REDMOND_LAT = 47.673988
    REDMOND_LON = -122.121513

    df["distance_to_redmond"] = df.apply(
        lambda x: haversine(
            x["lat"],
            x["long"],
            REDMOND_LAT,
            REDMOND_LON
        ),
        axis=1
    )

    # Airport

    AIRPORT_LAT = 47.4502
    AIRPORT_LON = -122.3088

    df["distance_to_airport"] = df.apply(
        lambda x: haversine(
            x["lat"],
            x["long"],
            AIRPORT_LAT,
            AIRPORT_LON
        ),
        axis=1
    )

    return df


# ==========================================================
# LOCATION CLUSTERS
# ==========================================================


def create_cluster_features(df):

    kmeans = KMeans(
        n_clusters=10,
        random_state=42
    )

    df["location_cluster"] = kmeans.fit_predict(
        df[["lat", "long"]]
    )

    # Save trained KMeans model
    os.makedirs("saved_models", exist_ok=True)

    joblib.dump(
        kmeans,
        "saved_models/kmeans.pkl"
    )

    print("KMeans model saved successfully!")

    return df


# ==========================================================
# FEATURE ENGINEERING PIPELINE
# ==========================================================

def engineer_features(df):

    print("\n" + "=" * 50)
    print("FEATURE ENGINEERING")
    print("=" * 50)

    df = create_basic_features(df)

    df = create_distance_features(df) 

    df = create_cluster_features(df)

    print("Feature Engineering Complete!")

    print(f"Current Shape : {df.shape}")

    return df