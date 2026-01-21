# 💬 Sentiment Analysis of Customer Reviews using Machine Learning

## 📌 Project Overview
Sentiment Analysis is a Natural Language Processing (NLP) technique used to determine whether textual data expresses **positive or negative sentiment**.

This project focuses on analyzing **customer reviews / tweets** and classifying them into **Positive** or **Negative** sentiment using **machine learning and NLP techniques**.  
The project demonstrates an end-to-end workflow including text preprocessing, feature extraction, model training, evaluation, and real-time sentiment prediction.

---

## 🎯 Project Objectives
- Perform text preprocessing on raw customer reviews
- Convert textual data into numerical features using TF-IDF
- Build a sentiment classification model
- Evaluate model performance using standard metrics
- Predict sentiment for new, unseen text inputs

---

## 📂 Dataset Information
- **Dataset Source**: Twitter Sentiment Analysis (public GitHub dataset)
- **Total Records**: ~31,962
- **Target Variable**: `sentiment`
  - `0` → Negative
  - `1` → Positive

### 🔢 Dataset Columns
| Column | Description |
|------|------------|
| text | Customer review / tweet text |
| sentiment | Sentiment label (0 = Negative, 1 = Positive) |

---

## 🔧 Text Preprocessing
The following NLP preprocessing steps were applied:
- Removal of special characters and numbers
- Conversion to lowercase
- Tokenization
- Stopword removal using NLTK
- Stemming using **PorterStemmer**
- Creation of a clean text corpus

---

## 🧠 Feature Engineering
- Applied **TF-IDF Vectorization**
- Limited features to **top 5000 words**
- Converted text data into numerical vectors suitable for ML models

---

## 🤖 Machine Learning Model
### 🔹 Logistic Regression
- Chosen for its efficiency and strong baseline performance in text classification
- Trained on TF-IDF transformed features
- Used for both batch prediction and single-sentence prediction

---

## 📊 Model Evaluation
The model was evaluated using:
- Accuracy
- Confusion Matrix
- Classification Report (Precision, Recall, F1-Score)

### ✅ Performance Results
- **Accuracy**: ~95%
- Strong performance on negative sentiment
- Moderate recall for positive sentiment due to class imbalance

---

## 📈 Evaluation Metrics Summary
| Metric | Value |
|------|------|
| Accuracy | ~95% |
| Precision (Positive) | ~0.91 |
| Recall (Positive) | ~0.34 |
| F1-Score (Positive) | ~0.50 |

---

## 🔮 Sentiment Prediction Function
The project includes a custom function to predict sentiment for new text input:

```python
predict_sentiment("This product is amazing and works great!")
