<<<<<<< HEAD
# Spam Email & SMS Classifier Using Machine Learning

This is an automated text classification application built using **Natural Language Processing (NLP)** and **Machine Learning** in Python. The platform features an interactive and premium dashboard interface built in **Streamlit** to classify emails/SMS messages as **Spam** or **Ham (Not Spam)**, analyze training data statistics, inspect keyword clouds, and compare different classification models.

---

## 🔮 Core Features

1. **Interactive Predictor:** Input any custom email or SMS and predict its classification with real-time confidence scores and custom danger alerts.
2. **One-Click Quick Templates:** Pre-load famous spam, standard personal, and formal office email templates to test instantly.
3. **Step-by-Step NLP Pipeline Visualizer:** Witness the exact pipeline operations transforming raw input text into lowercase, tokens, stopword-filtered text, and stemmed roots.
4. **Interactive Data Dashboard:** Analyze word length/character count distributions and explore keyword word clouds for spam and ham corpuses.
5. **Model Evaluation & Comparison:** Investigate metrics (Accuracy, Precision, Recall, F1-Score) and confusion matrices across 4 algorithms (Naive Bayes, Logistic Regression, Linear SVM, and Random Forest).

---

## 📁 Directory Structure

```
spam_email_classifier/
│
├── dataset/
│      spam.csv                # Downloaded raw dataset (SMS Spam Collection)
│      cleaned_spam.csv        # Preprocessed tokenized dataset for analytics
│
├── model/
│      model.pkl               # Saved Multinomial Naive Bayes model
│      vectorizer.pkl          # Saved TF-IDF Vectorizer (max_features = 3000)
│      comparison_metrics.json # Performance metrics across all algorithms
│
├── preprocess.py              # Text cleaning, stopword removal, and stemming pipeline
├── train_model.py             # Script to download dataset, preprocess, train, and save models
├── app.py                     # High-fidelity Streamlit web application
├── requirements.txt           # Python dependency specifications
└── README.md                  # Project documentation (this file)
```

---

## ⚙️ Installation & Usage Guide

### 1. Prerequisites
Ensure you have Python (version 3.8 or higher) installed.

### 2. Install Dependencies
Open your command terminal, navigate to the project workspace directory, and install the required libraries:
```bash
pip install -r requirements.txt
```

### 3. Train Models
Run the training pipeline script. This script automatically checks and downloads the standard **SMS Spam Collection dataset (5,500+ items)**, cleans it, processes the text, vectorizes it using TF-IDF, trains multiple models, and exports the model files:
```bash
python train_model.py
```
*Note: If the dataset cannot be downloaded due to network issues, a resilient mock fallback dataset is generated.*

### 4. Run the Streamlit Dashboard
Launch the web interface locally:
```bash
streamlit run app.py
```
This will open the application in your default web browser (typically at `http://localhost:8501`).

---

## 🔬 NLP Processing Pipeline

Each text message undergoes the following preprocessing steps (in `preprocess.py`):
1. **Lowercase Conversion:** Unifies casing across all text.
2. **Word Tokenization:** Splits paragraph string into individual words and punctuation tokens.
3. **Punctuation & Character Removal:** Strips all punctuation marks, keeping only alphanumeric terms.
4. **Stopwords Filtering:** Removes English stopwords (e.g., *the, is, at, which, on*) that don't add semantic value for classification.
5. **Porter Stemming:** Reduces words to their core root stems (e.g., *Congratulations -> congratul*, *winning -> win*, *winner -> win*).

---

## 📊 Feature Extraction & Models

*   **TF-IDF (Term Frequency-Inverse Document Frequency):** Preprocessed tokens are converted to numerical feature vectors with `max_features=3000` to capture term importance.
*   **Primary Model:** **Multinomial Naive Bayes (MNB)** is the primary model since it is extremely fast and effective for document classification.
*   **Evaluation Metrics (Tested on 1,033 messages):**
    *   **Multinomial Naive Bayes:** Accuracy: ~97.48% | Precision: ~97.92%
    *   **Logistic Regression:** Accuracy: ~96.22% | Precision: ~97.59%
    *   **Support Vector Machine:** Accuracy: ~98.26% | Precision: ~97.17%
    *   **Random Forest:** Accuracy: ~97.58% | Precision: ~97.94%

*Why Naive Bayes is chosen:* High **Precision** is crucial for spam classifiers because it minimizes **False Positives** (i.e. blocking regular legitimate emails).
=======
# spam-email-classifier
>>>>>>> 72fcba2ba83d5bde3c87832ee0554cf26cc1edf8
