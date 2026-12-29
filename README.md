# Indian PatentLens

A Streamlit app to classify, search and explore patent records across 8 technology categories.

> Academic project built entirely on synthetic data. It does not reflect real Indian Patent Office filings and is not for prior-art clearance or legal advice.

## Features
- Classifies a patent title and abstract into 8 categories
- Keyword-based similarity search (TF-IDF cosine similarity)
- Filing trends and applicant mix charts
- Model comparison and confusion matrix
- CSV export

## Categories
Agriculture Technology, Artificial Intelligence, Biotechnology, Electronics, Healthcare, Pharmaceutical Technology, Renewable Energy, Telecommunications

## Data
2,000 synthetic records in 1,170 patent families, 250 per category.

## Results
5-fold cross-validation, with each test fold holding sub-topics unseen in training:

| Model | Accuracy | Macro F1 |
|---|---|---|
| Naive Bayes | 85.3% | 0.851 |
| Logistic Regression | 88.6% | 0.882 |
| Linear SVM | 92.3% | 0.922 |

A patent-family split with Logistic Regression scored 100%, which was too optimistic for this template-like data. The stricter sub-topic split is reported instead.

## Limitations
- Performance on real patents is untested
- Always assigns one of the 8 categories, even to unrelated text

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
