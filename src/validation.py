import pandas as pd

def validate_data(df):
    """
    Validate the dataset before preprocessing.
    """

    print("\n" + "=" * 50)
    print("DATA VALIDATION")
    print("=" * 50)

    # Shape
    print(f"\nDataset Shape: {df.shape}")

    # Data Types
    print("\nData Types:")
    print(df.dtypes)

    # Missing Values
    print("\nMissing Values:")
    print(df.isnull().sum())

    # Duplicate Rows
    duplicates = df.duplicated().sum()
    print(f"\nDuplicate Rows: {duplicates}")

    # Summary Statistics
    print("\nSummary Statistics:")
    print(df.describe())

    print("\nValidation Complete!")

    return df