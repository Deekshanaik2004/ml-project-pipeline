from fastapi import FastAPI
import tensorflow as tf
import numpy as np

app = FastAPI()

model = tf.keras.models.load_model("model/recommendation_model.keras")

@app.get("/")
def home():
    return {"message": "Recommendation API running"}

@app.post("/predict")

def predict(user_id:int, movie_id:int):

    data = np.array([[user_id,movie_id]])

    prediction = model.predict(data)

    return {"predicted_rating": float(prediction[0][0])}