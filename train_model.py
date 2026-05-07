import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# LOAD DATA
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

# LABELS
fake["label"] = 0
true["label"] = 1

# COMBINE DATA
df = pd.concat([fake, true], axis=0)

# SHUFFLE
df = df.sample(frac=1).reset_index(drop=True)

# INPUT / OUTPUT
text = df["text"]
label = df["label"]

# TF-IDF
vectorizer = TfidfVectorizer(stop_words="english")

x = vectorizer.fit_transform(text)

# TRAIN TEST SPLIT
x_train, x_test, y_train, y_test = train_test_split(
    x,
    label,
    test_size=0.2,
    random_state=42
)

# TRAIN MODEL
model = LogisticRegression(max_iter=1000)

model.fit(x_train, y_train)

# SAVE MODEL
pickle.dump(model, open("model.pkl", "wb"))

# SAVE VECTORIZER
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("MODEL SAVED SUCCESSFULLY")