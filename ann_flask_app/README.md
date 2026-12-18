---
title: ANN Banknote Predictor
emoji: 💶
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# ANN Banknote Predictor (Flask)

AI Lab Task 5 - deploying an Artificial Neural Network with Flask.
**Student:** Roman Qaria (24108137), BS (AI)-5A, SZABIST Islamabad.

## Project description
A web app that predicts whether a banknote is **genuine or forged** from four numerical
image features (`variance`, `skewness`, `curtosis`, `entropy`). The prediction comes from an
ANN (2 hidden layers: 16 and 8 ReLU neurons, sigmoid output) trained in Lab Task 4.

- **Dataset:** Banknote Authentication, UCI Machine Learning Repository
  (https://archive.ics.uci.edu/dataset/267/banknote+authentication) - public, for educational use.
- **Problem type:** binary classification (target column `class`: 0 = genuine, 1 = forged)

## Project structure
```
app.py             Flask application (routes, validation, prediction)
train_model.py     trains the ANN and saves the model + preprocessing objects
ann_model.keras    saved ANN model
scaler.joblib      saved StandardScaler (same scaling as training)
metadata.json      feature order, class names, value ranges
templates/         HTML pages (home, form, result)
static/style.css   styling
requirements.txt   Python dependencies
Dockerfile         deployment configuration (Hugging Face Docker Space)
```

## Installation and run locally
Use Python 3.10-3.12.
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
python train_model.py           # creates ann_model.keras, scaler.joblib, metadata.json
python app.py                   # open http://127.0.0.1:5000
```

## How to use
1. Open the home page and click **Make a prediction**.
2. Enter a number in each of the four fields and press **Predict**.
3. The result page shows the predicted class, the probability of each class and your input.
   Empty or non-numeric input shows a clear error message.

## How prediction works
Form values -> validation -> array in the training feature order -> `scaler.transform` ->
ANN `model.predict` (sigmoid probability) -> class (>= 0.5 = forged) -> result page.

## Deployment
Deployed as a Docker Space on Hugging Face (`sdk: docker`, `app_port: 7860`); the `Dockerfile`
starts the app with gunicorn on port 7860.

## Acknowledgement
Dataset: Lohweg, V. - Banknote Authentication, UCI Machine Learning Repository.
