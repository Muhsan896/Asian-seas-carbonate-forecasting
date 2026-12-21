# Original Step 7 definitions, extracted without its execution loop.
from pathlib import Path

import json

import random

import time

import numpy as np

import pandas as pd

import torch

import torch.nn as nn

from sklearn.linear_model import Ridge

from sklearn.pipeline import make_pipeline

from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import TimeSeriesSplit, GridSearchCV

from xgboost import XGBRegressor

import matplotlib as mpl

import matplotlib.pyplot as plt

REGIONS = {
    "Arabian_Sea": "Arabian Sea",
    "Bay_of_Bengal": "Bay of Bengal",
    "East_China_Sea_System": "East China Sea–Yellow Sea–Bohai",
    "South_China_Sea": "South China Sea",
}

TARGETS = {
    "OmegaAr": r"$\Omega_{\mathrm{Ar}}$",
    "OmegaCa": r"$\Omega_{\mathrm{Ca}}$",
}

OCEAN = ["SST", "SSS", "MLD"]

CLIMATE = ["PDO", "AMO", "NAO", "IOD", "ENSO"]

CO2 = "Atmospheric_CO2_ppm"

FEATURE_SETS = {
    "All_features": [CO2] + OCEAN + CLIMATE,
    "CO2_only": [CO2],
    "Without_CO2": OCEAN + CLIMATE,
    "Without_climate_indices": [CO2] + OCEAN,
}

ALL_MODELS = [
    "Ridge",
    "XGB",
    "LSTM",
    "Ridge+XGB",
    "Ridge+LSTM",
]

ABLATION_MODELS = [
    "Ridge",
    "Ridge+XGB",
    "Ridge+LSTM",
]

TEST_BLOCKS = [
    (2005, 2008),
    (2009, 2012),
    (2013, 2016),
    (2017, 2020),
    (2021, 2024),
]

EXPECTED = pd.date_range(
    "1985-01-01", "2024-12-01", freq="MS"
)

WINDOW = 12

VALIDATION_MONTHS = 36

MAX_EPOCHS = 150

PATIENCE = 15

BATCH_SIZE = 32

LEARNING_RATE = 0.001

SEED = 42

DPI = 600

RESUME = True

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_COLORS = {
    "Ridge": "#0072B2",
    "XGB": "#D55E00",
    "LSTM": "#009E73",
    "Ridge+XGB": "#E69F00",
    "Ridge+LSTM": "#CC79A7",
}

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def metrics(observed, predicted):

    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    error = predicted - observed

    mse = float(np.mean(error ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(error)))
    bias = float(np.mean(error))

    sst = float(
        np.sum((observed - observed.mean()) ** 2)
    )

    r2 = (
        1 - np.sum(error ** 2) / sst
        if sst > 0 else np.nan
    )

    observed_sd = float(
        np.std(observed, ddof=0)
    )

    return {
        "N": len(observed),
        "R2": float(r2),
        "RMSE": rmse,
        "MSE": mse,
        "MAE": mae,
        "Bias": bias,
        "nRMSE_by_observed_SD":
            rmse / observed_sd
            if observed_sd > 0 else np.nan,
    }

def fit_ridge(X, y):
    """
    Tune alpha using expanding time-series splits.
    Standardization occurs inside each CV training fold.
    """

    pipeline = make_pipeline(
        StandardScaler(),
        Ridge(),
    )

    search = GridSearchCV(
        pipeline,
        param_grid={
            "ridge__alpha": np.logspace(-3, 3, 13)
        },
        scoring="neg_mean_squared_error",
        cv=TimeSeriesSplit(n_splits=4),
        n_jobs=1,
        refit=True,
    )

    search.fit(X, y)

    return search.best_estimator_

def make_xgb(seed):

    return XGBRegressor(
        objective="reg:squarederror",
        n_estimators=400,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=4,
        tree_method="hist",
    )

class LSTMRegressor(nn.Module):

    def __init__(self, n_features):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=24,
            num_layers=1,
            batch_first=True,
        )

        self.output = nn.Linear(24, 1)

    def forward(self, x):
        sequence, _ = self.lstm(x)
        return self.output(sequence[:, -1, :]).squeeze(-1)

def make_sequences(X, end_indices):

    return np.stack([
        X[i - WINDOW + 1:i + 1]
        for i in end_indices
    ]).astype(np.float32)

def train_epochs(
    model, X, y, epochs,
    validation=None,
    early_stopping=False,
):
    """
    Used first for epoch selection, then for refitting
    with the selected number of epochs.
    """

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )

    loss_function = nn.MSELoss()

    X_tensor = torch.as_tensor(
        X, dtype=torch.float32
    )
    y_tensor = torch.as_tensor(
        y, dtype=torch.float32
    )

    best_loss = np.inf
    best_epoch = 1
    no_improvement = 0

    if validation is not None:
        X_val, y_val = validation

        X_val = torch.as_tensor(
            X_val,
            dtype=torch.float32,
            device=DEVICE,
        )
        y_val = torch.as_tensor(
            y_val,
            dtype=torch.float32,
            device=DEVICE,
        )

    for epoch in range(1, epochs + 1):

        model.train()
        order = torch.randperm(len(y_tensor))

        for start in range(0, len(order), BATCH_SIZE):

            idx = order[start:start + BATCH_SIZE]

            xb = X_tensor[idx].to(DEVICE)
            yb = y_tensor[idx].to(DEVICE)

            optimizer.zero_grad()

            prediction = model(xb)
            loss = loss_function(prediction, yb)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0
            )

            optimizer.step()

        if validation is not None:

            model.eval()

            with torch.no_grad():
                validation_loss = float(
                    loss_function(
                        model(X_val), y_val
                    ).item()
                )

            if validation_loss < best_loss - 1e-6:
                best_loss = validation_loss
                best_epoch = epoch
                no_improvement = 0
            else:
                no_improvement += 1

            if early_stopping and no_improvement >= PATIENCE:
                break

    return best_epoch if validation is not None else epochs

def lstm_predict(
    X_all,
    training_target,
    n_train,
    test_indices,
    seed,
):
    """
    1. Select epoch count using a chronological validation tail.
    2. Refit on all outer-training data.
    3. Predict test targets from observed predictor sequences.

    training_target contains only the outer-training targets.
    No test target enters scaling, validation or fitting.
    """

    set_seed(seed)

    cutoff = n_train - VALIDATION_MONTHS

    if cutoff <= WINDOW + 24:
        raise ValueError("Insufficient LSTM training history.")

    # Inner-training scalers only.
    x_scaler = StandardScaler().fit(
        X_all[:cutoff]
    )

    y_scaler = StandardScaler().fit(
        training_target[:cutoff, None]
    )

    X_scaled = x_scaler.transform(X_all)

    y_scaled = y_scaler.transform(
        training_target[:, None]
    ).ravel()

    train_end = np.arange(
        WINDOW - 1, cutoff
    )
    validation_end = np.arange(
        cutoff, n_train
    )

    model = LSTMRegressor(
        X_all.shape[1]
    ).to(DEVICE)

    best_epoch = train_epochs(
        model,
        make_sequences(X_scaled, train_end),
        y_scaled[train_end],
        MAX_EPOCHS,
        validation=(
            make_sequences(X_scaled, validation_end),
            y_scaled[validation_end],
        ),
        early_stopping=True,
    )

    del model

    # Refit scalers and model using the full outer-training period.
    x_scaler = StandardScaler().fit(
        X_all[:n_train]
    )

    y_scaler = StandardScaler().fit(
        training_target[:, None]
    )

    X_scaled = x_scaler.transform(X_all)
    y_scaled = y_scaler.transform(
        training_target[:, None]
    ).ravel()

    set_seed(seed)

    model = LSTMRegressor(
        X_all.shape[1]
    ).to(DEVICE)

    all_training_end = np.arange(
        WINDOW - 1, n_train
    )

    train_epochs(
        model,
        make_sequences(X_scaled, all_training_end),
        y_scaled[all_training_end],
        best_epoch,
    )

    X_test = make_sequences(
        X_scaled, test_indices
    )

    model.eval()
    predictions = []

    with torch.no_grad():
        for start in range(0, len(X_test), 128):

            batch = torch.as_tensor(
                X_test[start:start + 128],
                dtype=torch.float32,
                device=DEVICE,
            )

            predictions.append(
                model(batch).cpu().numpy()
            )

    prediction_scaled = np.concatenate(predictions)

    prediction = y_scaler.inverse_transform(
        prediction_scaled[:, None]
    ).ravel()

    del model

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return prediction, best_epoch
