<div align="center">
# 💬 Sentiment Analysis of Customer Reviews
### NLP · TF-IDF · Logistic Regression · Text Classification
Classify customer text as positive or negative using a reproducible NLP pipeline.
![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white) ![NLP](https://img.shields.io/badge/NLP-Text%20Classification-6D5DFC?style=for-the-badge) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
</div>
---
## Overview
This project demonstrates an end-to-end NLP workflow for classifying customer reviews/tweets into positive and negative sentiment.
## 🎯 Objectives
- Clean and preprocess raw text
- Transform text into numerical features
- Build a sentiment classifier
- Evaluate classification performance
- Predict sentiment for unseen text
## 🔄 NLP Pipeline
**Raw Text → Cleaning → Tokenization → Stopword Removal → Stemming → TF-IDF → Logistic Regression → Evaluation → Prediction**
## 📊 Dataset
The project uses the public Twitter Sentiment Analysis dataset referenced by the original project. It contains approximately 31,962 records.
| Column | Meaning |
|---|---|
| `text` | Review/tweet text |
| `sentiment` | `0` = Negative, `1` = Positive |
## 🧹 Text Preprocessing
Lowercasing, special-character/number removal, tokenization, NLTK stopword removal and Porter stemming are applied.
## 🔢 Feature Engineering
TF-IDF Vectorization is used with a maximum of 5,000 features.
## 🤖 Model
**Logistic Regression** is used for text classification and single-text prediction.
## 📈 Results
The original project reports approximately **95% accuracy**.
| Metric | Reported value |
|---|---:|
| Accuracy | ~95% |
| Positive precision | ~0.91 |
| Positive recall | ~0.34 |
| Positive F1 | ~0.50 |
> Results depend on the dataset split and preprocessing configuration used in the notebook.
## 📁 Repository
| File | Purpose |
|---|---|
| `Sentiment_Analysis_Customer_Reviews.ipynb` | Main NLP workflow |
| `Sentiment_Analysis_Customer_Reviews.pdf` | Project report |
| `README.md` | Documentation |
## ▶️ Run Locally
1. Clone the repository.
2. Install: `pip install pandas numpy matplotlib seaborn scikit-learn nltk jupyter`
3. Open `Sentiment_Analysis_Customer_Reviews.ipynb`.
4. Run the cells sequentially.
## 🛠️ Tech Stack
**Python · Pandas · NumPy · Scikit-learn · NLTK · Matplotlib · Seaborn · Jupyter**
## 👤 Author
**Yash Bhupesh Aware** · AI / ML · Data Analytics · Python
[GitHub](https://github.com/yashaware) · [LinkedIn](https://linkedin.com/in/yash-aware-a5980330b)
---
*Educational NLP project focused on practical text classification.*