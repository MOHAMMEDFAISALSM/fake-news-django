# ==========================================================
# Fake News Detection Training Script (DEEP LEARNING FINAL)
#
# FIX v3: Correctly saves tokenizer.json (no json.dumps)
# ADDED: Generates Confusion Matrix and ROC Curve plots
# ==========================================================

import pandas as pd
import numpy as np
import os
import json
import nltk
from nltk.corpus import stopwords

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, GRU, Dense, SpatialDropout1D
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# --- Imports for plotting ---
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay

# ===== CONFIG =====
data_folder = r"D:\faisal-VS\faisal project\cybernaut\dataset"
fake_path = os.path.join(data_folder, "Fake.csv")
true_path = os.path.join(data_folder, "True.csv")

output_folder = r"detect/ml"
mdl_path = os.path.join(output_folder, "model.keras")
tokenizer_path = os.path.join(output_folder, "tokenizer.json")
config_path = os.path.join(output_folder, "model_config.json")

# Define paths for plot images
plot_output_folder = r"detect/static/detect" 
cm_plot_path = os.path.join(plot_output_folder, "dl_confusion_matrix.png")
roc_plot_path = os.path.join(plot_output_folder, "dl_roc_curve.png")

VOCAB_SIZE = 20000
MAX_LEN = 250
EMBEDDING_DIM = 128

# ===== LOAD DATA =====
print("📂 Loading datasets...")
df_fake = pd.read_csv(fake_path)
df_true = pd.read_csv(true_path)

# ===== PREPARE & LABEL DATA =====
print("🏷️ Labeling data...")
df_fake["label"] = 0
df_true["label"] = 1

print("🔗 Combining datasets...")
df = pd.concat([df_fake, df_true], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

df["content"] = df["title"].astype(str) + " " + df["text"].astype(str)
df = df.dropna(subset=["content"])
df = df[df["content"].str.strip() != ""]

print(f"✅ Loaded {len(df)} total articles.")

# ===== SPLIT DATA =====
print(f"\n🧩 Splitting data...")
X = df["content"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Training samples: {len(X_train)}, Testing samples: {len(X_test)}")

# ===== DEEP LEARNING PREPROCESSING =====
print("🧠 Building Keras Tokenizer...")
tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train)

print("🔡 Converting text to sequences...")
X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

print(f"🔢 Padding sequences to max length of {MAX_LEN}...")
X_train_pad = pad_sequences(X_train_seq, maxlen=MAX_LEN, padding='post', truncating='post')
X_test_pad = pad_sequences(X_test_seq, maxlen=MAX_LEN, padding='post', truncating='post')

# ===== BUILD THE DEEP LEARNING MODEL =====
print("🤖 Building the GRU (Deep Learning) model...")
model = Sequential([
    Embedding(input_dim=VOCAB_SIZE, output_dim=EMBEDDING_DIM, input_length=MAX_LEN),
    SpatialDropout1D(0.3),
    GRU(128, return_sequences=False),
    Dense(1, activation='sigmoid')
])

model.summary()

# ===== COMPILE THE MODEL =====
print(" compiling model...")
model.compile(
    loss='binary_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

# ===== MODEL TRAINING =====
print("🏃‍♂️ Training the Deep Learning model... (This will take a while!)")
callbacks = [
    EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)
]

history = model.fit(
    X_train_pad, y_train,
    epochs=5,
    batch_size=64,
    validation_data=(X_test_pad, y_test),
    callbacks=callbacks,
    verbose=1
)

print("✅ Model training completed!")

# ===== EVALUATION =====
print("\n📊 Evaluating model performance...")
pred_probs = model.predict(X_test_pad)
pred_classes = (pred_probs > 0.5).astype(int)
print(classification_report(y_test, pred_classes, digits=4, target_names=['Fake (0)', 'Real (1)']))

# ===== SAVE MODEL AND TOKENIZER =====
print("\n💾 Saving Keras model and tokenizer...")
os.makedirs(output_folder, exist_ok=True)

# 1. Save the model
model.save(mdl_path)
print(f"✅ Keras model saved! -> {mdl_path}")

# --- THIS IS THE FIX ---
# 2. Save the tokenizer
tokenizer_json = tokenizer.to_json()
with open(tokenizer_path, 'w', encoding='utf-8') as f:
    f.write(tokenizer_json) # NO MORE json.dumps()
print(f"✅ Tokenizer saved! -> {tokenizer_path}")

# 3. Save the config
config = {'max_len': MAX_LEN}
with open(config_path, 'w', encoding='utf-8') as f:
    f.write(json.dumps(config))
print(f"✅ Model config saved! -> {config_path}")

# ===== NEW: VISUALIZATION (for Deep Learning model) =====
print("\n🎨 Generating and saving plots...")

# Create the static folder if it doesn't exist
os.makedirs(plot_output_folder, exist_ok=True)

# --- 1. Confusion Matrix ---
try:
    cm = confusion_matrix(y_test, pred_classes, labels=[0, 1])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Fake', 'Real'])
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Confusion Matrix (Deep Learning Model)")
    plt.savefig(cm_plot_path)
    print(f"✅ Confusion Matrix saved to: {cm_plot_path}")
    plt.close()
except Exception as e:
    print(f"❌ Error saving Confusion Matrix: {e}")

# --- 2. ROC Curve ---
try:
    # We need the probabilities (pred_probs) for the ROC curve
    RocCurveDisplay.from_predictions(y_test, pred_probs)
    plt.title("ROC Curve (Deep Learning Model)")
    plt.plot([0, 1], [0, 1], "r--", label="Chance")
    plt.legend()
    plt.savefig(roc_plot_path)
    print(f"✅ ROC Curve saved to: {roc_plot_path}")
    plt.close()
except Exception as e:
    print(f"❌ Error saving ROC Curve: {e}")

print("\n🎉 Deep Learning upgrade complete! Model and plots are ready.")