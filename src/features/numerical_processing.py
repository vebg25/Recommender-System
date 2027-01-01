"""Median imputation, standardization, and missingness indicators."""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


class NumericalPreprocessor:
    def __init__(self):
        self.feature_names = None
        self.missing_columns = None
        self.imputer = None
        self.scaler = None

    @staticmethod
    def _clean(X):
        return X.replace([np.inf, -np.inf], np.nan)

    def fit(self, X):
        X = self._clean(X)
        self.feature_names = X.columns.tolist()
        self.missing_columns = X.columns[X.isna().any()].tolist()
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        values = self.imputer.fit_transform(X)
        self.scaler = StandardScaler()
        self.scaler.fit(values)
        return self

    def transform(self, X):
        if self.imputer is None or self.scaler is None:
            raise RuntimeError("Call fit before transform.")
        X = self._clean(X)
        missing = set(self.feature_names) - set(X.columns)
        if missing:
            raise ValueError(f"Missing required numerical columns: {sorted(missing)}")
        X = X[self.feature_names]
        values = self.scaler.transform(self.imputer.transform(X))
        indicators = X[self.missing_columns].isna().to_numpy(dtype=np.float32)
        if indicators.shape[1]:
            values = np.concatenate([values, indicators], axis=1)
        return values.astype(np.float32)

    def fit_transform(self, X):
        return self.fit(X).transform(X)
