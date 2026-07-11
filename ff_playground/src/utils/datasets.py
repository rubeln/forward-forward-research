import pandas as pd

FETCH_CALIFORNIA_HOUSING = "fetch_california_housing"


def load_raw_dataset(source):
    """Load a labeled regression dataset as a DataFrame with the target as the last column.

    If `source` equals FETCH_CALIFORNIA_HOUSING, the California Housing dataset is loaded
    via sklearn's fetch_california_housing() instead of reading a local CSV file. Its
    features are already averaged per household (MedInc, HouseAge, AveRooms, AveBedrms,
    Population, AveOccup, Latitude, Longitude) and its target (MedHouseVal) is already in
    units of $100,000, so no manual rescaling of the target is needed before the pipeline's
    MinMaxScaler normalizes everything to [0, 1].

    Any other value of `source` is treated as a path to a CSV file and read the same way
    the pipeline always has (last column is the target).
    """
    if source == FETCH_CALIFORNIA_HOUSING:
        from sklearn.datasets import fetch_california_housing
        bunch = fetch_california_housing(as_frame=True)
        return bunch.frame

    return pd.read_csv(source, na_values='?', comment='\t', sep=',', header=0)
