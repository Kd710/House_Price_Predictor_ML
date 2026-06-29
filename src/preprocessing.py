import pandas as pd

def preprocess_data(df):
    """
    Perform preprocessing and cleaning.
    """

    print("\n" + "=" * 50)
    print("DATA PREPROCESSING")
    print("=" * 50)

    # -------------------------
    # Convert Date
    # -------------------------

    df["date"] = pd.to_datetime(df["date"])

    # -------------------------
    # Remove ID
    # -------------------------

    df = df.drop(columns=["id"])

    print("Converted 'date' to datetime.")

    print("Removed 'id' column.")

    print(f"\nCurrent Shape: {df.shape}")

    return df