import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from nltk.sentiment import SentimentIntensityAnalyzer

sns.set_style("whitegrid")
df = pd.read_csv("/home/claude/churn_nlp/data/customer_churn_nlp.csv")

IMG = "/home/claude/churn_nlp/images"

# 1. Churn distribution
plt.figure(figsize=(6,4))
sns.countplot(data=df, x="churn", palette=["#4C72B0","#DD8452"])
plt.title("Churn Distribution")
plt.xlabel("Churn (0 = No, 1 = Yes)")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(f"{IMG}/01_churn_distribution.png", dpi=120)
plt.close()

# 2. Tenure vs Churn
plt.figure(figsize=(6,4))
sns.boxplot(data=df, x="churn", y="tenure_months", palette=["#4C72B0","#DD8452"])
plt.title("Tenure (Months) vs Churn")
plt.tight_layout()
plt.savefig(f"{IMG}/02_tenure_vs_churn.png", dpi=120)
plt.close()

# 3. Monthly Charges vs Churn
plt.figure(figsize=(6,4))
sns.boxplot(data=df, x="churn", y="monthly_charges", palette=["#4C72B0","#DD8452"])
plt.title("Monthly Charges vs Churn")
plt.tight_layout()
plt.savefig(f"{IMG}/03_charges_vs_churn.png", dpi=120)
plt.close()

# 4. Support calls vs churn
plt.figure(figsize=(6,4))
sns.barplot(data=df, x="churn", y="support_calls", palette=["#4C72B0","#DD8452"], estimator=np.mean)
plt.title("Average Support Calls by Churn")
plt.tight_layout()
plt.savefig(f"{IMG}/04_support_calls_vs_churn.png", dpi=120)
plt.close()

# 5. Sentiment score distribution
sia = SentimentIntensityAnalyzer()
df["sentiment"] = df["feedback_text"].apply(lambda x: sia.polarity_scores(x)["compound"])

plt.figure(figsize=(6,4))
sns.histplot(data=df, x="sentiment", hue="churn", bins=30, kde=True, palette=["#4C72B0","#DD8452"])
plt.title("Sentiment Score Distribution by Churn")
plt.tight_layout()
plt.savefig(f"{IMG}/05_sentiment_distribution.png", dpi=120)
plt.close()

# 6. Text length distribution
df["text_length"] = df["feedback_text"].apply(lambda x: len(x.split()))
plt.figure(figsize=(6,4))
sns.histplot(data=df, x="text_length", hue="churn", bins=20, palette=["#4C72B0","#DD8452"])
plt.title("Feedback Text Length by Churn")
plt.tight_layout()
plt.savefig(f"{IMG}/06_text_length.png", dpi=120)
plt.close()

# 7. WordCloud - Churned customers
churn_text = " ".join(df[df.churn==1]["feedback_text"])
wc = WordCloud(width=800, height=400, background_color="white", colormap="Reds").generate(churn_text)
plt.figure(figsize=(10,5))
plt.imshow(wc, interpolation="bilinear")
plt.axis("off")
plt.title("Word Cloud - Churned Customers")
plt.tight_layout()
plt.savefig(f"{IMG}/07_wordcloud_churn.png", dpi=120)
plt.close()

# 8. WordCloud - Retained customers
retain_text = " ".join(df[df.churn==0]["feedback_text"])
wc2 = WordCloud(width=800, height=400, background_color="white", colormap="Greens").generate(retain_text)
plt.figure(figsize=(10,5))
plt.imshow(wc2, interpolation="bilinear")
plt.axis("off")
plt.title("Word Cloud - Retained Customers")
plt.tight_layout()
plt.savefig(f"{IMG}/08_wordcloud_retained.png", dpi=120)
plt.close()

# 9. Correlation heatmap
plt.figure(figsize=(6,5))
corr = df[["tenure_months","monthly_charges","support_calls","satisfaction_score","sentiment","churn"]].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(f"{IMG}/09_correlation_heatmap.png", dpi=120)
plt.close()

print("EDA complete. Images saved to", IMG)
print(df[["sentiment","text_length"]].describe())
