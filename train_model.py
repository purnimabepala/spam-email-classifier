import os
import urllib.request
import json
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from preprocess import clean_text

# Define directories
DATASET_DIR = "dataset"
DATASET_PATH = os.path.join(DATASET_DIR, "spam.csv")
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "comparison_metrics.json")

# Ensure directories exist
os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

def download_dataset():
    """Download the SMS Spam Collection dataset if not already present."""
    if os.path.exists(DATASET_PATH):
        print(f"Dataset already exists at {DATASET_PATH}.")
        return

    url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
    print(f"Downloading dataset from {url}...")
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response:
            content = response.read().decode('utf-8')
            
        lines = content.strip().split('\n')
        data = []
        for line in lines:
            parts = line.split('\t')
            if len(parts) >= 2:
                data.append({'v1': parts[0], 'v2': parts[1]})
                
        df = pd.DataFrame(data)
        df.to_csv(DATASET_PATH, index=False, encoding='utf-8')
        print(f"Dataset downloaded and saved to {DATASET_PATH} successfully. Count: {len(df)}")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        # Create a small sample fallback dataset just in case
        print("Creating a fallback mock dataset...")
        mock_data = {
            "v1": ["ham", "spam", "ham", "spam", "ham", "spam", "ham", "spam"],
            "v2": [
                "Hey, how are you? Long time no see.",
                "Congratulations! You won a $1000 gift card. Call 1800-FREE-MONEY to claim now!",
                "Are we still meeting for lunch tomorrow at 1 PM?",
                "URGENT! Your mobile number was awarded £1,500. Click here to claim your reward.",
                "Yes, I'll be home late tonight. Don't wait up.",
                "Free entry in 2 a weekly comp to win FA Cup final tickets 21st May 2005. Text FA to 87121 to receive entry.",
                "Ok, see you later.",
                "Private! Your 2004 Account Statement for 07753012345 shows 800 un-redeemed points. Call 0871989823 now."
            ]
        }
        df_mock = pd.DataFrame(mock_data)
        df_mock.to_csv(DATASET_PATH, index=False, encoding="latin-1")
        print("Fallback dataset created.")

def main():
    # 1. Download/Load dataset
    download_dataset()
    
    print("Loading dataset...")
    try:
        df = pd.read_csv(DATASET_PATH, encoding="utf-8")
    except Exception as e:
        print(f"Failed to read CSV with utf-8: {e}. Trying latin-1...")
        df = pd.read_csv(DATASET_PATH, encoding="latin-1")
        
    print(f"Dataset loaded. Shape: {df.shape}")
    
    # 2. Data Cleaning
    # Drop columns not needed (Unnamed: 2, Unnamed: 3, Unnamed: 4 if they exist)
    cols_to_keep = ['v1', 'v2']
    cols_present = [c for c in cols_to_keep if c in df.columns]
    
    if len(cols_present) == 2:
        df = df[cols_to_keep]
        df.rename(columns={'v1': 'label', 'v2': 'message'}, inplace=True)
    else:
        # Fallback if names are different
        df = df.iloc[:, :2]
        df.columns = ['label', 'message']
        
    # Drop duplicate rows
    initial_len = len(df)
    df.drop_duplicates(keep='first', inplace=True)
    print(f"Dropped {initial_len - len(df)} duplicates. Remaining records: {len(df)}")
    
    # 3. Label conversion (spam -> 1, ham -> 0)
    df['label'] = df['label'].map({'spam': 1, 'ham': 0})
    
    # 4. Text Preprocessing
    print("Preprocessing text (this may take a minute)...")
    df['cleaned_message'] = df['message'].apply(clean_text)
    
    # Remove any rows where cleaning resulted in empty text
    df = df[df['cleaned_message'] != ""]
    print(f"Remaining records after filtering empty strings: {len(df)}")
    
    # Save cleaned csv for quick analytics in Streamlit
    df.to_csv(os.path.join(DATASET_DIR, "cleaned_spam.csv"), index=False)
    
    # 5. Feature Extraction (TF-IDF)
    print("Vectorizing text with TF-IDF...")
    tfidf = TfidfVectorizer(max_features=3000)
    X = tfidf.fit_transform(df['cleaned_message']).toarray()
    y = df['label'].values
    
    # 6. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Train set: {X_train.shape[0]} records, Test set: {X_test.shape[0]} records")
    
    # 7. Model Training & Evaluation
    models = {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Support Vector Machine": LinearSVC(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }
    
    comparison_metrics = {}
    
    print("\nTraining and evaluating models:")
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred).tolist()  # convert numpy array to list for JSON serialization
        
        print(f"  Accuracy:  {acc:.4f}")
        print(f"  Precision: {prec:.4f} (Crucial for spam - lower false positives!)")
        print(f"  Recall:    {rec:.4f}")
        print(f"  F1 Score:  {f1:.4f}")
        
        comparison_metrics[name] = {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "confusion_matrix": cm
        }
        
    # Save the main model (Multinomial Naive Bayes as requested)
    best_model = models["Multinomial Naive Bayes"]
    
    print(f"\nSaving best model (Naive Bayes) to {MODEL_PATH}...")
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(best_model, f)
        
    print(f"Saving vectorizer to {VECTORIZER_PATH}...")
    with open(VECTORIZER_PATH, 'wb') as f:
        pickle.dump(tfidf, f)
        
    print(f"Saving comparative metrics to {METRICS_PATH}...")
    with open(METRICS_PATH, 'w') as f:
        json.dump(comparison_metrics, f, indent=4)
        
    print("Training process finished successfully!")

if __name__ == "__main__":
    main()
