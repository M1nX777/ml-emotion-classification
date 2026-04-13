"""this is the last assignment of Meachine learning
   this is the first part of our model with the use of Tf idf + logistic regression to 
   to predic the accuracy of the model on a classification model 
   and this was made by group 32 comprised of:
   Miruna Lungu (S5882206)
   Andrejs Tupikins (S5607442)
   Prayer Aguebor (S5901782)
"""
"""libriaies used for Tf ids + logistic"""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay , classification_report
"""data from hugging face make of 416809 rows × 2 columns 
   with labes :
[sadness 0 , joy 1, love 2, anger 3, fear 4, surpirse 5]

their percentages in the data distribution:
[sadness 29.2%, joy 33.5%, love 8.2%, anger 13.5%, fear 12.1%, surpirse 3.6%]"""
data = pd.read_parquet("emotion_data.parquet")

X_text = data["text"]
y = data["label"]
from sklearn.model_selection import train_test_split

"""split for the train 70 / 30 """
X_Train, X_temp, y_train, y_temp = train_test_split(
    X_text, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

"""split for the validation and test 15% each"""
X_val, X_Test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.5,
    random_state=42,
    stratify=y_temp
)
vectorizer = TfidfVectorizer(stop_words="english", max_features=30000)

X_train = vectorizer.fit_transform(X_Train)
X_val_vect = vectorizer.transform(X_val)
model = LogisticRegression(max_iter=1000, class_weight="balanced")

model.fit(X_train, y_train)
val_preds = model.predict(X_val_vect)

target_names = ["sadness", "joy", "love", "anger", "fear", "surprise"]

print(classification_report(y_val, val_preds, target_names=target_names))
X_test_vect = vectorizer.transform(X_Test)
test_preds = model.predict(X_test_vect)

print(classification_report(y_test, test_preds, target_names=target_names, digits=4))
ConfusionMatrixDisplay.from_predictions(y_test, test_preds,display_labels=target_names, cmap="Blues")
"""and example string to test accuracy"""

sentences = [
    "She was sad when she heard the news.",
    "today is a sad day for the johnson family.",
    "He jumped with joy when he won the prize.",
    "Their laughter filled the room with joy.",
    "i think she likes me back",
    "The painting was of a sunny beach side and it was lovely",
    "His anger was evident after the argument.",
    "She slammed the door in anger.",
    "A sudden fear gripped him in the dark alley.",
    "She hesitated, paralyzed by fear.",
    "i was so surprised when she told me she won the lottery",
    "The unexpected visitor caused a moment of surprise.",
]

test_vect = vectorizer.transform(sentences)
pred = model.predict(test_vect)

predicted_labels = [target_names[i] for i in pred]

for sentence, label in zip(sentences, predicted_labels):
    print(f'Sentence: "{sentence}"\nPredicted emotion: {label}\n');