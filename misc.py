import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler


def load_data():
    """
    Load Boston Housing dataset from the provided URL and create a DataFrame.
    """
    data_url = "http://lib.stat.cmu.edu/datasets/boston"
    raw_df = pd.read_csv(data_url, sep=r"\s+", skiprows=22, header=None)

    data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
    target = raw_df.values[1::2, 2]

    feature_names = [
        "CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE",
        "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT"
    ]

    df = pd.DataFrame(data, columns=feature_names)
    df["MEDV"] = target
    return df


def split_data(df, target_col="MEDV", test_size=0.2, random_state=42):
    """
    Split dataframe into train and test sets.
    """
    X = df.drop(columns=[target_col]).values
    y = df[target_col].values
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def preprocess_features(X_train, X_test, scale=False):
    """
    Optionally scale features. Useful for models like KernelRidge.
    """
    if not scale:
        return X_train, X_test

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled


def train_model(model, X_train, y_train):
    """
    Fit the model on training data.
    """
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """
    Return Mean Squared Error on test data.
    """
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    return mse