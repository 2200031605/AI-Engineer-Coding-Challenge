import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from preprocess import clean_text

# Load dataset
df = pd.read_csv("data/Sample_Support_Emails_Dataset.csv")

# Clean text
df["clean_text"] = df["subject"].fillna("") + " " + df["body"].fillna("")
df["clean_text"] = df["clean_text"].apply(clean_text)

# TF-IDF + KMeans clustering
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=500)),
    ("kmeans", KMeans(n_clusters=3, random_state=42))
])

df["cluster"] = pipeline.fit_predict(df["clean_text"])

print(df[["subject", "cluster"]])
df.to_csv("data/clustered_emails.csv", index=False)
print("✅ Results saved to data/clustered_emails.csv")
