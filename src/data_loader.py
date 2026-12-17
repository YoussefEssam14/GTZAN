"""Loading the CSV and splitting it into train / validation / test sets."""
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


@dataclass
class DataSplits:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def load_data(path=config.DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    return pd.read_csv(path)


def split_data(df: pd.DataFrame) -> DataSplits:
    X = df.drop(columns=config.DROP_COLUMNS + [config.TARGET])
    y = df[config.TARGET]

    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, train_size=config.TRAIN_SIZE, stratify=y,
        random_state=config.RANDOM_SEED)
    # The remaining 30 % is split in half
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=config.TEST_SIZE / (1 - config.TRAIN_SIZE),
        stratify=y_rest, random_state=config.RANDOM_SEED)
    return DataSplits(X_train, X_val, X_test, y_train, y_val, y_test)
