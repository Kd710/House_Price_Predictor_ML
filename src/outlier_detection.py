import pandas as pd # pyright: ignore[reportMissingModuleSource]


# ==========================================================
# OUTLIER DETECTION
# ==========================================================

def detect_outliers(df):

    print("\n" + "=" * 50)
    print("OUTLIER DETECTION")
    print("=" * 50)

    numeric_columns = df.select_dtypes(include=["int64", "float64"]).columns

    total_outliers = 0

    for column in numeric_columns:

        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)

        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        outliers = ((df[column] < lower) | (df[column] > upper)).sum()

        total_outliers += outliers

        print(f"{column:<20} : {outliers}")

    print("\nTotal Outlier Values:", total_outliers)

    return df


# ==========================================================
# REMOVE OBVIOUS DATA ERRORS
# ==========================================================

def remove_invalid_rows(df):

    print("\nRemoving obvious invalid records...")

    before = len(df)

    df = df[df["bedrooms"] > 0]
    df = df[df["bathrooms"] > 0]
    df = df[df["sqft_living"] > 300]

    after = len(df)

    print(f"Rows Removed : {before-after}")

    print(f"Rows Remaining : {after}")

    return df


# ==========================================================
# COMPLETE OUTLIER PIPELINE
# ==========================================================

def outlier_pipeline(df):

    detect_outliers(df)

    df = remove_invalid_rows(df)

    print("\nOutlier Detection Complete!")

    return df