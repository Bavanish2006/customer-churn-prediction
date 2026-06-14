"""
Generates a synthetic Customer Churn dataset based on customer feedback text (NLP).
Combines textual reviews with structured account features.
"""
import pandas as pd
import numpy as np
import random

np.random.seed(42)
random.seed(42)

N = 3000

# ---- Text templates ----
churn_phrases = [
    "I am extremely disappointed with the service, planning to cancel my subscription.",
    "This product is terrible, customer support never responds, I want a refund.",
    "Too expensive for what you get, switching to a competitor next month.",
    "The app keeps crashing and nobody from support helps, I'm done with this.",
    "Worst experience ever, billing errors every month, cancelling now.",
    "I have been waiting for a resolution for weeks, very frustrating, leaving soon.",
    "Quality has gone down a lot, not worth the money anymore, unsubscribing.",
    "Customer service was rude and unhelpful, I will not renew my plan.",
    "Constant outages and slow response times, switching providers.",
    "I regret signing up, the features promised were never delivered, cancelling.",
    "Hidden charges keep appearing on my bill, I'm closing my account.",
    "The product stopped working and support ignored my tickets, time to leave.",
    "Way too many bugs, unreliable service, I'm moving to another company.",
    "I feel cheated by the pricing changes, this is my last month here.",
    "Poor communication, delayed deliveries, I cannot continue with this service."
]

retain_phrases = [
    "I love this product, it has made my life so much easier every day.",
    "Great customer support, they resolved my issue within minutes, very happy.",
    "The new update is fantastic, really improved the overall experience.",
    "Excellent value for money, I would recommend this to everyone.",
    "Very satisfied with the service, planning to upgrade to the premium plan.",
    "The app works smoothly and the interface is intuitive, great job team.",
    "Quick response from support and the issue was fixed immediately, thanks.",
    "I have been a loyal customer for years and continue to enjoy the service.",
    "Pricing is fair and features keep getting better, very pleased overall.",
    "Smooth experience overall, no complaints, will continue using this.",
    "The team went above and beyond to help me, truly impressed with the care.",
    "Reliable service with minimal downtime, happy with my subscription.",
    "Easy to use, great features, and helpful staff, highly recommend.",
    "Renewed my subscription again, consistently good quality and support.",
    "Everything works as expected, satisfied customer here, no issues at all."
]

neutral_phrases = [
    "The service is okay, nothing special but it gets the job done.",
    "I have mixed feelings, some features are good but others need work.",
    "Average experience, support took a while to respond but resolved it.",
    "It works fine for basic needs, though pricing could be more competitive.",
    "Not bad, not great, just an average product overall.",
]

filler_words = ["honestly", "to be fair", "overall", "by the way", "just so you know",
                 "for what it's worth", "lately", "recently", "these days", "i guess",
                 "you know", "in general", "so far", "right now", "at this point"]

def add_noise(text):
    words = text.split()
    if random.random() < 0.6:
        filler = random.choice(filler_words)
        pos = random.randint(0, len(words))
        words = words[:pos] + filler.split() + words[pos:]
    if random.random() < 0.2 and len(words) > 6:
        words = words[:random.randint(6, len(words))]
    return " ".join(words)

def make_text(label, noisy_label):
    if noisy_label == 1:
        base = random.choice(churn_phrases)
    elif noisy_label == 0 and random.random() < 0.15:
        base = random.choice(neutral_phrases)
    else:
        base = random.choice(retain_phrases)
    return add_noise(base)

rows = []
for i in range(N):
    churn_prob = np.random.rand()
    label = 1 if churn_prob < 0.32 else 0

    tenure = np.random.randint(1, 72)
    monthly_charges = round(np.random.uniform(20, 120), 2)
    support_calls = np.random.poisson(3 if label == 1 else 1)
    satisfaction_score = np.random.randint(1, 4) if label == 1 else np.random.randint(3, 6)

    # bias tenure/charges slightly for churners
    if label == 1:
        tenure = max(1, int(tenure * np.random.uniform(0.3, 0.8)))
        monthly_charges = round(monthly_charges * np.random.uniform(1.0, 1.3), 2)

    # Introduce label/text mismatch ~18% of the time to simulate real-world noise
    if random.random() < 0.18:
        noisy_label = 1 - label
    else:
        noisy_label = label

    text = make_text(label, noisy_label)

    rows.append({
        "customer_id": f"CUST{10000+i}",
        "tenure_months": tenure,
        "monthly_charges": monthly_charges,
        "support_calls": support_calls,
        "satisfaction_score": satisfaction_score,
        "feedback_text": text,
        "churn": label
    })

df = pd.DataFrame(rows)
df.to_csv("/home/claude/churn_nlp/data/customer_churn_nlp.csv", index=False)
print(df.shape)
print(df['churn'].value_counts())
print(df.head())
