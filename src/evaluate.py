import tensorflow as tf
import pandas as pd

def evaluate():

    model = tf.keras.models.load_model("model/recommendation_model.keras")

    df = pd.read_csv("data/movie_ratings_5000_rows.csv")

    X = df[['user_id','movie_id']]
    y = df['rating']

    loss, mae = model.evaluate(X, y)

    print("Loss:", loss)
    print("MAE:", mae)

if __name__ == "__main__":
    evaluate()