# Implementing Twitter Hate-Speech Detection Using Rule-Based NLP

An interactive, full-stack NLP analytics web application that preprocesses Twitter-style messages using **NLTK** and classifies text into **Hate Speech**, **Offensive Language**, or **Neutral** using deterministic, explainable **Rule-Based Natural Language Processing** (without machine learning models or external AI APIs).

## Features & Modules

1. **User Dashboard**: Displays live SQLite totals (total analyzed, hate speech, offensive language, neutral counts), Chart.js Doughnut and Bar charts, and recent classifications.
2. **Hate Speech Detector**: Large Twitter-style input box with character counter, quick test presets, immediate classification, rule score breakdown, detected keywords with frequencies, matched linguistic patterns, and human-readable reasoning.
3. **Text Preprocessing Pipeline**: Step-by-step NLTK inspector showing lowercasing, URL & special character removal, word tokenization, English stop-word removal, and Porter stemming.
4. **Rule-Based NLP Engine**: Separate weighted keyword dictionaries (`HATE_SPEECH_KEYWORDS`, `OFFENSIVE_KEYWORDS`, `NEUTRAL_KEYWORDS`), stem matching, regex linguistic patterns, severe hate-pattern priority override, and anti-hate counter-speech context mitigation.
5. **Analysis History**: SQLite persistence (`hate_speech.db`) with live search, category filtering, individual delete, and clear-all with confirmation modal.
6. **Evaluation Metrics**: Dynamically computes Accuracy, Macro Precision, Macro Recall, Macro F1-Score, 3x3 Confusion Matrix, and per-class breakdowns against a 40-tweet labelled test dataset.
7. **Sample Dataset**: 40 labelled Twitter-style records across all 3 categories with one-click batch testing.

## Technology Stack

- **Frontend**: HTML5, CSS3 (Purple & Dark-Blue theme), JavaScript, Chart.js
- **Backend**: Python Flask
- **NLP**: NLTK (`word_tokenize`, `stopwords`, `PorterStemmer`)
- **Database**: SQLite

## Running Locally

```bash
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in your browser.
