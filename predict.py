import joblib

model = joblib.load("../model/model.pkl")
vectorizer = joblib.load("../model/vectorizer.pkl")

# Sample text
text = ["This product is very bad"]

text_vec = vectorizer.transform(text)

prediction = model.predict(text_vec)

print("Prediction (1=Positive, 0=Negative):", prediction[0])