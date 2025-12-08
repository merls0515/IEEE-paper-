"""
Epilepsy Detection using LSTM on Synthetic EEG Data
---------------------------------------------------

This script demonstrates a complete deep learning pipeline for
epilepsy detection using Long Short-Term Memory (LSTM) networks.

Steps:
1. Generate synthetic EEG-like time-series data
2. Build an LSTM-based classification model
3. Train and validate the model
4. Evaluate performance (loss, accuracy)
5. Visualize Confusion Matrix, ROC Curve and Precision-Recall Curve
"""

# ------------------------------ Imports -------------------------------- #

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.optimizers import Adam

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)

import matplotlib.pyplot as plt
import seaborn as sns


# ---------------------- Synthetic EEG Data Generator -------------------- #

def generate_synthetic_eeg_data(n_samples, n_timesteps, n_features, n_classes):
    """
    Generates synthetic EEG-like time-series data.

    Parameters:
        n_samples   : Number of samples (EEG segments)
        n_timesteps : Number of time steps per sample
        n_features  : Number of features/channels per timestep
        n_classes   : Number of target classes (2: non-epileptic, epileptic)

    Returns:
        X : Input data, shape = (n_samples, n_timesteps, n_features)
        y : One-hot encoded labels, shape = (n_samples, n_classes)
    """
    X = np.zeros((n_samples, n_timesteps, n_features))
    y = np.zeros((n_samples, n_classes))

    for i in range(n_samples):
        # Random time-series simulating EEG activity
        X[i] = np.random.randn(n_timesteps, n_features)

        # Randomly assign a class (0 or 1) and one-hot encode
        label = np.random.randint(0, n_classes)
        y[i, label] = 1

    return X, y


# --------------------------- Model Definition --------------------------- #

def build_lstm_model(input_shape, n_classes):
    """
    Builds a stacked LSTM model for sequence classification.
    """
    model = Sequential()

    # First LSTM layer returns the full sequence
    model.add(
        LSTM(
            units=128,
            return_sequences=True,
            input_shape=input_shape,
        )
    )

    # Second LSTM layer returns only final hidden state
    model.add(LSTM(units=64))

    # Output layer for classification
    model.add(Dense(n_classes, activation="softmax"))

    return model


# --------------------------------- Main -------------------------------- #

if __name__ == "__main__":
    # ---------------- Configuration ---------------- #
    n_samples = 1000
    n_timesteps = 10
    n_features = 5
    n_classes = 2

    # ------------- Data Generation ----------------- #
    X, y = generate_synthetic_eeg_data(
        n_samples=n_samples,
        n_timesteps=n_timesteps,
        n_features=n_features,
        n_classes=n_classes,
    )

    input_shape = (n_timesteps, n_features)

    # ----------------- Build Model ----------------- #
    model = build_lstm_model(input_shape, n_classes)

    model.compile(
        loss="categorical_crossentropy",
        optimizer=Adam(),
        metrics=["accuracy"],
    )

    # ----------------- Train Model ----------------- #
    history = model.fit(
        X,
        y,
        epochs=50,
        batch_size=32,
        validation_split=0.2,
        verbose=1,
    )

    # ---------------- Evaluate Model --------------- #
    loss, accuracy = model.evaluate(X, y, verbose=0)
    print(f"Test accuracy: {accuracy:.2f}")
    print(f"Test loss: {loss:.4f}")

    # ----------------- Predictions ----------------- #
    y_pred_prob = model.predict(X)              # probabilities for each class
    y_pred = np.argmax(y_pred_prob, axis=1)     # predicted class index
    y_true = np.argmax(y, axis=1)               # true class index

    # ================= Confusion Matrix ================= #
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Non-Epileptic", "Epileptic"],
        yticklabels=["Non-Epileptic", "Epileptic"],
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

    # ================= ROC Curve ======================= #
    # Use probabilities for the positive class (Epileptic = 1)
    y_score = y_pred_prob[:, 1]

    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random baseline")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.show()

    # ================= Precision–Recall Curve ========= #
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)

    plt.figure(figsize=(6, 5))
    plt.fill_between(recall, precision, alpha=0.3)
    plt.plot(recall, precision, linewidth=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision–Recall Curve (AP = {ap:.2f})")
    plt.tight_layout()
    plt.show()
