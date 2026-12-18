"""
LAB TASK 5 - Step 2: Flask web application that serves the trained ANN.
Student : Roman Qaria | Reg No: 24108137 | BS (AI)-5A
"""
import json
import math
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
from flask import Flask, render_template, request
from tensorflow import keras

app = Flask(__name__)

# ---- load the saved model + preprocessing objects ONCE when the server starts ----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = keras.models.load_model(os.path.join(BASE_DIR, "ann_model.keras"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.joblib"))
with open(os.path.join(BASE_DIR, "metadata.json")) as f:
    meta = json.load(f)

FEATURES = meta["feature_names"]            # same feature order as training
CLASS_NAMES = meta["class_names"]
STATS = meta["feature_stats"]


def validate(form):
    """Return (values_in_order, errors). Checks empty, non-numeric and non-finite input."""
    values, errors = [], []
    for name in FEATURES:
        raw = (form.get(name) or "").strip()
        if raw == "":
            errors.append(f"'{name}' is empty. Please enter a value.")
            continue
        try:
            num = float(raw)
        except ValueError:
            errors.append(f"'{name}' must be a number (you entered '{raw}').")
            continue
        if math.isnan(num) or math.isinf(num):
            errors.append(f"'{name}' must be a finite number.")
            continue
        values.append(num)
    return values, errors


@app.route("/")
def home():
    return render_template("home.html", dataset=meta["dataset"], features=FEATURES)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template("predict.html", features=FEATURES, stats=STATS,
                               form={}, errors=[])

    values, errors = validate(request.form)
    if errors:                                              # show a clear error + keep the input
        return render_template("predict.html", features=FEATURES, stats=STATS,
                               form=request.form, errors=errors), 400

    x = np.array([values], dtype="float32")                 # 1 row, features in training order
    x_scaled = scaler.transform(x)                          # SAME scaling as training
    p_class1 = float(model.predict(x_scaled, verbose=0)[0][0])   # sigmoid output = P(class 1)
    label = 1 if p_class1 >= 0.5 else 0

    return render_template(
        "result.html",
        prediction=CLASS_NAMES[str(label)],
        label=label,
        prob_class1=round(p_class1 * 100, 2),
        prob_class0=round((1 - p_class1) * 100, 2),
        class0=CLASS_NAMES["0"], class1=CLASS_NAMES["1"],
        inputs=list(zip(FEATURES, values)),
    )


if __name__ == "__main__":
    # local run:  python app.py   ->  http://127.0.0.1:5000
    app.run(host="127.0.0.1", port=5000, debug=False)
