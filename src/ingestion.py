import pandas as pd

def load_data(file_path):
    """
    Load the raw dataset.

    Parameters
    ----------
    file_path : str
        Path to the dataset.

    Returns
    -------
    pd.DataFrame
        Raw dataframe.
    """

    df = pd.read_csv(file_path)

    print("=" * 50)
    print("DATA INGESTION")
    print("=" * 50)

    print(f"Dataset Shape : {df.shape}")

    print("\nColumns:")
    print(df.columns.tolist())

    return df