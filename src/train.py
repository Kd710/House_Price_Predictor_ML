import numpy as np # pyright: ignore[reportMissingImports]

from sklearn.model_selection import train_test_split # pyright: ignore[reportMissingModuleSource]
from sklearn.compose import ColumnTransformer # pyright: ignore[reportMissingModuleSource]
from sklearn.preprocessing import StandardScaler # pyright: ignore[reportMissingModuleSource]


# ==========================================================
# PREPARE DATA
# ==========================================================

def prepare_data(df):

    print("\n" + "=" * 50)
    print("MODEL TRAINING")
    print("=" * 50)

    # --------------------------
    # FEATURE MATRIX
    # --------------------------

    X = df[[
        "house_age",
        "bedrooms",
        "bathrooms",
        "sqft_living",
        "sqft_lot",
        "floors",
        "waterfront",
        "view",
        "condition",
        "grade",
        "sqft_above",
        "sqft_basement",
        "yr_built",
        "yr_renovated",
        "zipcode",
        "lat",
        "long",
        "location_cluster",
        "sqft_living15",
        "sqft_lot15",
        "total_rooms",
        "living_lot_ratio",
        "is_renovated",
        "luxury_score",
        "basement_ratio",
        "sale_month",
        "log_sqft_living",
        "log_sqft_lot",
        "quality_space",
        "distance_to_seattle",
        "bathroom_bedroom_ratio",
        "distance_to_bellevue",
        "distance_to_redmond",
        "grade_view",
        "distance_to_airport"        
    ]]

    # --------------------------
    # TARGET
    # --------------------------

    y = np.log1p(df["price"])

    # --------------------------
    # TRAIN TEST SPLIT
    # --------------------------

    X_train, X_test, y_train, y_test = train_test_split(

        X,

        y,

        test_size=0.20,

        random_state=42

    )


    # --------------------------
    # SCALER
    # --------------------------

    numeric_features = X.columns.tolist()

    preprocessor = ColumnTransformer(

        transformers=[

            (

                "num",

                StandardScaler(),

                numeric_features

            )

        ]

    )

    # --------------------------
    # INFORMATION
    # --------------------------

    print(f"Training Shape : {X_train.shape}")

    print(f"Testing Shape  : {X_test.shape}")

    print(f"Number of Features : {len(X_train.columns)}")

    print("\nTrain/Test Split Complete!")

    return (

        X_train,

        X_test,

        y_train,

        y_test,

        preprocessor

    )