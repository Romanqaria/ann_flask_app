"""
LAB TASK 5 - Step 1: Train the ANN from Lab Task 4 and SAVE everything the web app needs.
Student : Roman Qaria | Reg No: 24108137 | BS (AI)-5A

Run once:   python train_model.py
Creates  :  ann_model.keras   (trained ANN)
            scaler.joblib     (fitted StandardScaler)
            metadata.json     (feature order, class names, value ranges)
"""
import json
import os
import random

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

# ---------------- CONFIG (same dataset / settings as Lab Task 4) ----------------
DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt"
LOCAL_COPY = "dataset_original.csv"          # put your Task-4 copy here, or it is downloaded
HAS_HEADER = False
COLUMN_NAMES = ["variance", "skewness", "curtosis", "entropy", "class"]
TARGET = "class"
CLASS_NAMES = {0: "Genuine banknote", 1: "Forged banknote"}   # label shown on the webpage
SEED, TEST_SIZE, VAL_SPLIT, EPOCHS, BATCH_SIZE = 42, 0.20, 0.20, 50, 32
HIDDEN_UNITS = (16, 8)

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
keras.utils.set_random_seed(SEED)

# ---------------- load data ----------------
if os.path.exists(LOCAL_COPY):
    df = pd.read_csv(LOCAL_COPY)
else:
    df = pd.read_csv(DATA_URL, header=0 if HAS_HEADER else None,
                     names=None if HAS_HEADER else COLUMN_NAMES)
    df.to_csv(LOCAL_COPY, index=False)
print("Dataset shape:", df.shape)

df = df.dropna()                                   # this dataset has no missing values
X = df.drop(columns=[TARGET])
y = df[TARGET].astype(int).values
feature_names = list(X.columns)                    # ORDER matters: the app uses the same order
print("Feature order:", feature_names)

# ---------------- same split + scaling as Task 4 ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train.values).astype("float32")   # fit on TRAIN only
X_test_s = scaler.transform(X_test.values).astype("float32")

# ---------------- same ANN as Task 4 (ReLU 16-8, sigmoid output, Adam, BCE) ----------------
model = keras.Sequential([layers.Input(shape=(X_train_s.shape[1],))] +
                         [layers.Dense(u, activation="relu") for u in HIDDEN_UNITS] +
                         [layers.Dense(1, activation="sigmoid")])
model.compile(optimizer=keras.optimizers.Adam(0.001),
              loss="binary_crossentropy", metrics=["accuracy"])
model.summary()
model.fit(X_train_s, y_train, validation_split=VAL_SPLIT,
          epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=2)

# ---------------- evaluate ----------------
pred = (model.predict(X_test_s, verbose=0).ravel() >= 0.5).astype(int)
print(f"\nTest accuracy: {accuracy_score(y_test, pred):.4f}")
print(f"Test F1-score: {f1_score(y_test, pred):.4f}")

# ---------------- SAVE model + preprocessing + metadata ----------------
model.save("ann_model.keras")
joblib.dump(scaler, "scaler.joblib")
metadata = {
    "feature_names": feature_names,
    "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
    "feature_stats": {c: {"min": float(X[c].min()), "max": float(X[c].max()),
                          "mean": float(X[c].mean())} for c in feature_names},
    "dataset": "Banknote Authentication (UCI Machine Learning Repository)",
}
with open("metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("\nSaved files: ann_model.keras, scaler.joblib, metadata.json")
