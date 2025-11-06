import joblib
import os
import pandas as pd  # <-- We need pandas
from textblob import TextBlob  # <-- Need this for sentiment

# ===== LOAD THE SINGLE scikit-learn PIPELINE MODEL =====
BASE = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE, 'model.joblib') # <-- Make sure it's .joblib

MDL = None

try:
    MDL = joblib.load(MODEL_PATH)
    print("✅ scikit-learn pipeline model (model.joblib) loaded successfully.")
except Exception as e:
    print(f"❌ ERROR loading model.joblib: {e}")


def predict_one(title, text):
    if not MDL:
        print("Model is not loaded. Cannot predict.")
        return 0, 0.0 # Return a default 'Fake' prediction

    # --- 1. Combine title and text ---
    if title:
        content = f"{title}. {text}"
    else:
        content = text
    
    # --- 2. Create the *exact same* new features as in training ---
    sentiment = TextBlob(str(content)).sentiment.polarity
    length = len(content)

    # --- 3. Create a DataFrame for the model ---
    # The scikit-learn pipeline expects a DataFrame with these columns
    data = {
        'content': [content],
        'sentiment': [sentiment],
        'length': [length]
    }
    X_df = pd.DataFrame(data)

    # --- 4. Make prediction ---
    proba = MDL.predict_proba(X_df)[0, 1]  # prob of REAL
    pred = 1 if proba >= 0.5 else 0
    
    return pred, float(proba)