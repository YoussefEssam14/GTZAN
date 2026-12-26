"""Loading the CSV and splitting it into train / validation / test sets."""
from dataclasses import dataclass

import numpy as np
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


## Building custom StandardScaler and OneHotLabelEncoder from scratch

class StandardScaler:
    """Z-score standardization using only the fit set's mean and std."""

    def fit(self, X):
        """Compute the mean and std of the training data.
        :param X: training data.
        :return: StandardScaler object."""
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        # avoid dividing by zero if a feature is constant
        self.std_ = np.where(std == 0.0, 1.0, std)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return (X - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class LabelEncoder:
    """Maps string class labels to sorted integer indices 0..C-1."""

    def fit(self, y):
        """Compute the one hot encoding for a dataset
        :params y: training data
        : return: LabelEncoder object fitted on the training labels only .
        """
        self.classes_ = np.unique(np.asarray(y))
        self.label_to_idx_ = {label: i for i, label in enumerate(self.classes_)}
        return self

    def transform(self, y):
        return np.array([self.label_to_idx_[label] for label in np.asarray(y)], dtype=np.int64)

    def fit_transform(self, y):
        return self.fit(y).transform(y)


@dataclass
class PreparedArrays:
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    class_names: np.ndarray


def prepare_nn_data(path=config.DATA_PATH) -> PreparedArrays:
    """Load, split, standardize using train stats only, and encode labels."""
    splits = split_data(load_data(path))

    scaler = StandardScaler().fit(splits.X_train)
    X_train = scaler.transform(splits.X_train)
    X_val = scaler.transform(splits.X_val)
    X_test = scaler.transform(splits.X_test)

    encoder = LabelEncoder().fit(splits.y_train)
    y_train = encoder.transform(splits.y_train)
    y_val = encoder.transform(splits.y_val)
    y_test = encoder.transform(splits.y_test)

    return PreparedArrays(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        class_names=encoder.classes_,
    )
