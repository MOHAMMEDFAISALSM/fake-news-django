# ==========================================================
# Fake News Detection Training Script (scikit-learn Version)
#
# Pipeline: [TF-IDF, Sentiment, Length] -> LogisticRegression
# Generates all 3 plots (CM, ROC, Feature Importance)
# ==========================================================

import pandas as pd
import numpy as np
import os
import joblib
import nltk
from nltk.corpus import stopwords
from textblob import TextBlob

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# Imports for plotting
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay

# ===== CONFIG =====
data_folder = r"D:\faisal-VS\faisal project\cybernaut\dataset"
fake_path = os.path.join(data_folder, "Fake.csv")
true_path = os.path.join(data_folder, "True.csv")

output_folder = r"detect/ml"
# This model will be saved as model.joblib
mdl_path = os.path.join(output_folder, "model.joblib")

# Define paths for plot images
plot_output_folder = r"detect/static/detect" 
cm_plot_path = os.path.join(plot_output_folder, "confusion_matrix.png")
roc_plot_path = os.path.join(plot_output_folder, "roc_curve.png")
fi_plot_path = os.path.join(plot_output_folder, "feature_importance.png")

# ===== LOAD DATA =====
print("📂 Loading datasets...")
df_fake = pd.read_csv(fake_path)
df_true = pd.read_csv(true_path)

# ===== PREPARE & LABEL DATA =====
print("🏷️ Labeling data...")
df_fake["label"] = 0  # 0 for Fake
df_true["label"] = 1  # 1 for Real

print("🔗 Combining datasets...")
df = pd.concat([df_fake, df_true], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"✅ Loaded {len(df_fake)} fake articles and {len(df_true)} real articles.")

# ===== FEATURE ENGINEERING =====
print("✨ Engineering new features (Sentiment, Length)...")
df["content"] = df["title"].astype(str) + " " + df["text"].astype(str)
df = df.dropna(subset=["content"])
df = df[df["content"].str.strip() != ""]

# Sentiment: -1 (very negative) to +1 (very positive)
df['sentiment'] = df['content'].apply(lambda x: TextBlob(str(x)).sentiment.polarity)
# Length: Character count
df['length'] = df['content'].apply(len)
print("✅ New features created!")

# ===== SPLIT DATA =====
print(f"\n🧩 Splitting data...")
X = df[['content', 'sentiment', 'length']]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Training samples: {len(X_train)}, Testing samples: {len(X_test)}")

# ===== BUILD THE PREPROCESSING PIPELINE =====
print("🛠️ Building processing pipeline...")
text_features_col = 'content'
numeric_features_cols = ['sentiment', 'length']

# Transformer for text data
text_transformer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words=list(stopwords.words("english")))

# Transformer for numerical data
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# ColumnTransformer to apply different transformers to different columns
preprocessor = ColumnTransformer(
    transformers=[
        ('text', text_transformer, text_features_col),
        ('num', numeric_transformer, numeric_features_cols)
    ],
    remainder='drop'
)

# ===== BUILD THE FULL MODEL PIPELINE =====
print("🚀 Building full model pipeline...")
mdl = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=300, n_jobs=-1))
])

# ===== MODEL TRAINING =====
print("🏃‍♂️ Training the full pipeline model...")
mdl.fit(X_train, y_train)
print("✅ Model training completed!")

# ===== EVALUATION =====
print("\n📊 Evaluating model performance...")
pred = mdl.predict(X_test)
print(classification_report(y_test, pred, digits=4, target_names=['Fake (0)', 'Real (1)']))

# ===== SAVE MODEL =====
print("\n💾 Saving ONE pipeline file...")
os.makedirs(output_folder, exist_ok=True)
joblib.dump(mdl, mdl_path)
print(f"✅ SINGLE model pipeline saved! -> {mdl_path}")

# ===== VISUALIZATION =====
print("\n🎨 Generating and saving plots...")

# Create the static folder if it doesn't exist
os.makedirs(plot_output_folder, exist_ok=True)

# --- 1. Confusion Matrix ---
try:
    cm = confusion_matrix(y_test, pred, labels=mdl.classes_)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Fake', 'Real'])
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Confusion Matrix (scikit-learn)")
    plt.savefig(cm_plot_path)
    print(f"✅ Confusion Matrix saved to: {cm_plot_path}")
    plt.close()
except Exception as e:
    print(f"❌ Error saving Confusion Matrix: {e}")

# --- 2. ROC Curve ---
try:
    RocCurveDisplay.from_estimator(mdl, X_test, y_test)
    plt.title("ROC Curve (scikit-learn)")
    plt.plot([0, 1], [0, 1], "r--", label="Chance") # Add a "chance" line
    plt.legend()
    plt.savefig(roc_plot_path)
    print(f"✅ ROC Curve saved to: {roc_plot_path}")
    plt.close()
except Exception as e:
    print(f"❌ Error saving ROC Curve: {e}")

# --- 3. Feature Importance Plot ---
print("Generating Feature Importance plot...")
try:
    preprocessor = mdl.named_steps['preprocessor']
    classifier = mdl.named_steps['classifier']
    
    text_features = preprocessor.named_transformers_['text'].get_feature_names_out()
    numeric_features = numeric_features_cols
    
    all_features = np.concatenate([text_features, numeric_features])
    coefficients = classifier.coef_[0]
    
    importance = pd.Series(coefficients, index=all_features)
    
    top_fake = importance.nsmallest(20)
    top_real = importance.nlargest(20)
    top_features = pd.concat([top_fake, top_real])
    
    plt.figure(figsize=(10, 12)) 
    top_features.plot(kind='barh', color=['#d9534f' if c < 0 else '#5cb85c' for c in top_features])
    plt.title('Top 20 Features (Fake vs. Real)')
    plt.xlabel('Coefficient Weight (Negative = Fake, Positive = Real)')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.savefig(fi_plot_path)
    print(f"✅ Feature Importance plot saved to: {fi_plot_path}")
    plt.close()

except Exception as e:
    print(f"❌ Error saving Feature Importance plot: {e}")
    
print("\n🎉 scikit-learn training complete! Model and all 3 plots are ready.")