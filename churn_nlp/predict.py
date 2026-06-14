"""
Inference script: load saved model artifacts and predict churn
for new customer feedback + account details.
"""
import pickle
from scipy.sparse import hstack, csr_matrix

MODELS = "/home/claude/churn_nlp/models"

with open(f"{MODELS}/best_model.pkl","rb") as f:
    model = pickle.load(f)
with open(f"{MODELS}/tfidf_vectorizer.pkl","rb") as f:
    tfidf = pickle.load(f)
with open(f"{MODELS}/scaler.pkl","rb") as f:
    scaler = pickle.load(f)


def predict_churn(feedback_text, tenure_months, monthly_charges, support_calls, satisfaction_score):
    text_vec = tfidf.transform([feedback_text])
    struct_vec = scaler.transform([[tenure_months, monthly_charges, support_calls, satisfaction_score]])
    X = hstack([text_vec, csr_matrix(struct_vec)])

    pred = model.predict(X)[0]
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(X)[0][1]
    else:
        prob = None

    return {
        "churn_prediction": int(pred),
        "churn_probability": round(float(prob), 4) if prob is not None else None,
        "label": "Churn" if pred == 1 else "No Churn"
    }


if __name__ == "__main__":
    sample = predict_churn(
        feedback_text="The service has been terrible lately, support never replies, I'm cancelling soon.",
        tenure_months=4,
        monthly_charges=89.5,
        support_calls=6,
        satisfaction_score=1
    )
    print(sample)

    sample2 = predict_churn(
        feedback_text="Really happy with the new update, customer support resolved my issue quickly!",
        tenure_months=36,
        monthly_charges=55.0,
        support_calls=0,
        satisfaction_score=5
    )
    print(sample2)
