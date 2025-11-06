import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ===== LOAD ALL DEEP LEARNING ASSETS =====
BASE = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE, 'model.keras')
TOKENIZER_PATH = os.path.join(BASE, 'tokenizer.json')
CONFIG_PATH = os.path.join(BASE, 'model_config.json')

MDL = None
TOKENIZER = None
MAX_LEN = 0

try:
    # 1. Load the trained Keras model
    MDL = load_model(MODEL_PATH)
    
    # --- THIS IS THE FIX ---
    # 2. Load the tokenizer
    # We read the file as a single string, then pass it to tokenizer_from_json
    with open(TOKENIZER_PATH, 'r', encoding='utf-8') as f:
        tokenizer_json_string = f.read()
        TOKENIZER = tokenizer_from_json(tokenizer_json_string)
    # --- END OF FIX ---
        
    # 3. Load the model config (for max_len)
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        config = json.load(f)
        MAX_LEN = config['max_len']
        
    print(f"✅ Deep Learning model, tokenizer, and config (max_len={MAX_LEN}) loaded.")

except Exception as e:
    print(f"❌ ERROR loading Deep Learning assets: {e}")


def predict_one(title, text):
    if not MDL or not TOKENIZER or MAX_LEN == 0:
        print("Model or assets are not loaded. Cannot predict.")
        return 0, 0.0 # Return a default 'Fake' prediction

    # 1. Combine title and text
    if title:
        content = f"{title}. {text}"
    else:
        content = text
    
    # 2. Convert text to sequence
    sequences = TOKENIZER.texts_to_sequences([content])
    
    # 3. Pad the sequence
    padded_sequence = pad_sequences(sequences, maxlen=MAX_LEN, padding='post', truncating='post')
    
    # 4. Make prediction
    proba = MDL.predict(padded_sequence, verbose=0)[0][0]
    pred = 1 if proba >= 0.5 else 0
    
    return pred, float(proba)