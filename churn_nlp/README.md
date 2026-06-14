# Customer Churn Prediction using NLP

A machine learning project that predicts customer churn by combining **NLP-based sentiment/text analysis** of customer feedback with structured account features (tenure, monthly charges, support calls, satisfaction score).

---

## Problem Statement

Customer churn — when customers stop using a company's product or service — directly impacts revenue and growth. Traditional churn models rely only on structured data (tenure, billing, usage), but **customer feedback, reviews, and support tickets contain rich signals** (frustration, dissatisfaction, intent to leave) that are often ignored.

**Goal:** Build a model that analyzes customer feedback text (using NLP techniques like TF-IDF and sentiment analysis) combined with account metadata to predict whether a customer is likely to churn, enabling proactive retention strategies.

---

## Dataset

This project uses a **synthetically generated dataset** (`data/customer_churn_nlp.csv`) of 3,000 customers, designed to mimic real-world churn data with realistic text patterns and label noise (~18% of feedback text doesn't perfectly match the churn label, simulating real-world ambiguity).

| Column | Description |
|---|---|
| `customer_id` | Unique customer identifier |
| `tenure_months` | Number of months the customer has been with the company |
| `monthly_charges` | Monthly subscription fee |
| `support_calls` | Number of support calls made |
| `satisfaction_score` | Self-reported satisfaction (1–5) |
| `feedback_text` | Free-text customer feedback/review |
| `churn` | Target variable (1 = churned, 0 = retained) |

**Generate the dataset yourself:**
```bash
python data/generate_dataset.py
```

> If you'd like to use a real-world dataset instead, the [Telco Customer Churn dataset (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) is a popular alternative — you can merge it with any free-text review dataset (e.g., app store reviews) for a similar NLP + tabular setup.

---

## Project Structure

```
churn_nlp/
├── data/
│   ├── generate_dataset.py        # Synthetic dataset generator
│   └── customer_churn_nlp.csv     # Generated dataset
├── notebooks/
│   ├── eda.py                     # Exploratory Data Analysis script
│   └── train_models.py            # Model training & comparison
├── images/                         # EDA & evaluation charts (see below)
├── models/                          # Saved model artifacts (.pkl)
├── outputs/
│   ├── model_comparison.csv
│   └── classification_report.txt
├── predict.py                      # Inference script
├── requirements.txt
└── README.md
```

---

## Approach

1. **Text preprocessing & feature extraction**: TF-IDF vectorization (unigrams + bigrams, 2000 features) on `feedback_text`.
2. **Sentiment analysis**: VADER sentiment scores computed during EDA to understand text-churn relationships.
3. **Feature fusion**: TF-IDF vectors combined with scaled structured features (tenure, charges, support calls, satisfaction).
4. **Modeling**: Trained and compared 4 classifiers — Logistic Regression, Linear SVM, Multinomial Naive Bayes, Random Forest.
5. **Evaluation**: Accuracy, Precision, Recall, F1-score, ROC-AUC, confusion matrix, ROC curves.

---

## Exploratory Data Analysis (EDA)

| Churn Distribution | Tenure vs Churn |
|---|---|
| ![churn distribution](images/01_churn_distribution.png) | ![tenure vs churn](images/02_tenure_vs_churn.png) |

| Monthly Charges vs Churn | Avg Support Calls by Churn |
|---|---|
| ![charges vs churn](images/03_charges_vs_churn.png) | ![support calls](images/04_support_calls_vs_churn.png) |

| Sentiment Score Distribution | Feedback Text Length |
|---|---|
| ![sentiment](images/05_sentiment_distribution.png) | ![text length](images/06_text_length.png) |

| Word Cloud - Churned Customers | Word Cloud - Retained Customers |
|---|---|
| ![wordcloud churn](images/07_wordcloud_churn.png) | ![wordcloud retained](images/08_wordcloud_retained.png) |

**Correlation Heatmap**

![correlation heatmap](images/09_correlation_heatmap.png)

---

## Model Comparison

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.9617** | **0.9602** | 0.9135 | **0.9363** | **0.9954** |
| Linear SVM | 0.9600 | 0.9497 | **0.9189** | 0.9341 | 0.9952 |
| Random Forest | 0.9283 | 0.8660 | 0.9081 | 0.8865 | 0.9764 |
| Multinomial Naive Bayes | 0.7983 | 0.6416 | 0.7838 | 0.7056 | 0.7871 |

![model comparison](images/10_model_comparison.png)

### Best Model: Logistic Regression

**Confusion Matrix**

![confusion matrix](images/11_confusion_matrix.png)

**ROC Curves**

![roc curves](images/12_roc_curves.png)

---

## Accuracy Metrics (Best Model — Logistic Regression)

```
              precision    recall  f1-score   support

    No Churn       0.96      0.98      0.97       415
       Churn       0.96      0.91      0.94       185

    accuracy                           0.96       600
   macro avg       0.96      0.95      0.95       600
weighted avg       0.96      0.96      0.96       600
```

- **Overall Accuracy: 96.17%**
- **ROC-AUC: 0.9954**
- The model performs strongly on both classes despite class imbalance (32% churn rate), thanks to combining textual sentiment signals with account-level features.

---

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate the dataset
python data/generate_dataset.py

# 3. Run EDA (generates images/)
python notebooks/eda.py

# 4. Train and compare models (generates outputs/ and models/)
python notebooks/train_models.py

# 5. Run inference on new feedback
python predict.py
```

### Sample Prediction
```python
from predict import predict_churn

predict_churn(
    feedback_text="The service has been terrible lately, support never replies, I'm cancelling soon.",
    tenure_months=4,
    monthly_charges=89.5,
    support_calls=6,
    satisfaction_score=1
)
# -> {'churn_prediction': 1, 'churn_probability': 1.0, 'label': 'Churn'}
```

---

## Future Improvements

- **Real-world data**: Replace synthetic data with actual customer support transcripts, reviews, or survey responses merged with CRM data.
- **Advanced NLP models**: Use transformer-based embeddings (BERT, DistilBERT, or sentence-transformers) instead of TF-IDF for richer semantic representation.
- **Class imbalance handling**: Apply SMOTE, class weighting, or threshold tuning to improve recall on the churn class.
- **Topic modeling**: Use LDA/BERTopic to extract churn-driver themes (e.g., pricing, support quality, bugs) for actionable business insights.
- **Hyperparameter tuning**: Grid/Bayesian search across TF-IDF parameters and model hyperparameters.
- **Explainability**: Add SHAP/LIME to explain individual churn predictions for customer success teams.
- **Time-series signals**: Incorporate sequences of feedback over time rather than a single snapshot.
- **Deployment**: Wrap `predict.py` into a Flask/FastAPI service or a Streamlit dashboard for business users.
- **Multilingual support**: Extend NLP pipeline to handle feedback in multiple languages.

---

## Tech Stack

- Python, pandas, numpy
- scikit-learn (TF-IDF, Logistic Regression, SVM, Naive Bayes, Random Forest)
- NLTK (VADER sentiment analysis)
- matplotlib, seaborn, wordcloud (visualization)

---

## License

This project is open-sourced under the MIT License.
