import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ==========================================================
# CREATE OUTPUT FOLDER
# ==========================================================

PLOT_FOLDER = "outputs/plots"

os.makedirs(PLOT_FOLDER, exist_ok=True)


# ==========================================================
# DATASET SUMMARY
# ==========================================================

def dataset_summary(df):

    print("\n" + "=" * 50)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 50)

    print(f"\nRows : {df.shape[0]}")
    print(f"Columns : {df.shape[1]}")

    print("\nColumn Names:")

    for column in df.columns:
        print(column)


# ==========================================================
# MISSING VALUES
# ==========================================================

def missing_values(df):

    print("\nMissing Values:")

    print(df.isnull().sum())


# ==========================================================
# SUMMARY STATISTICS
# ==========================================================

def summary_statistics(df):

    print("\nSummary Statistics:")

    print(df.describe())


# ==========================================================
# CORRELATION MATRIX
# ==========================================================

def correlation_matrix(df):

    corr = df.corr(numeric_only=True)

    corr.to_csv("outputs/correlation_matrix.csv")

    print("\nCorrelation Matrix Saved")


# ==========================================================
# PRICE DISTRIBUTION
# ==========================================================

def plot_price_distribution(df):

    plt.figure(figsize=(8,5))

    plt.hist(df["price"], bins=40)

    plt.title("House Price Distribution")

    plt.xlabel("Price")

    plt.ylabel("Count")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOT_FOLDER,
            "price_distribution.png"
        )
    )

    plt.close()


# ==========================================================
# LIVING AREA DISTRIBUTION
# ==========================================================

def plot_sqft_distribution(df):

    plt.figure(figsize=(8,5))

    plt.hist(df["sqft_living"], bins=40)

    plt.title("Living Area Distribution")

    plt.xlabel("Square Feet")

    plt.ylabel("Count")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOT_FOLDER,
            "sqft_living_distribution.png"
        )
    )

    plt.close()


# ==========================================================
# BEDROOM DISTRIBUTION
# ==========================================================

def plot_bedrooms(df):

    plt.figure(figsize=(8,5))

    df["bedrooms"].value_counts().sort_index().plot(
        kind="bar"
    )

    plt.title("Bedroom Distribution")

    plt.xlabel("Bedrooms")

    plt.ylabel("Count")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOT_FOLDER,
            "bedrooms_distribution.png"
        )
    )

    plt.close()


# ==========================================================
# BATHROOM DISTRIBUTION
# ==========================================================

def plot_bathrooms(df):

    plt.figure(figsize=(8,5))

    plt.hist(df["bathrooms"], bins=20)

    plt.title("Bathroom Distribution")

    plt.xlabel("Bathrooms")

    plt.ylabel("Count")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOT_FOLDER,
            "bathrooms_distribution.png"
        )
    )

    plt.close()


# ==========================================================
# LIVING AREA VS PRICE
# ==========================================================

def plot_price_vs_sqft(df):

    plt.figure(figsize=(8,6))

    plt.scatter(
        df["sqft_living"],
        df["price"],
        alpha=0.4
    )

    plt.title("Living Area vs Price")

    plt.xlabel("Living Area")

    plt.ylabel("Price")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOT_FOLDER,
            "living_vs_price.png"
        )
    )

    plt.close()


# ==========================================================
# RUN COMPLETE EDA
# ==========================================================

def run_eda(df):

    dataset_summary(df)

    missing_values(df)

    summary_statistics(df)

    correlation_matrix(df)

    plot_price_distribution(df)

    plot_sqft_distribution(df)

    plot_bedrooms(df)

    plot_bathrooms(df)

    plot_price_vs_sqft(df)

    print("\nEDA Completed Successfully!")

    print(f"\nPlots saved in : {PLOT_FOLDER}")

    return df