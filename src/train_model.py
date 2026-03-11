import tensorflow as tf
import pandas as pd
import mlflow
import mlflow.tensorflow
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/movie_ratings_5000_rows.csv")

X = df[['user_id','movie_id']]
y = df['rating']

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)

mlflow.set_experiment("movie_recommendation")

with mlflow.start_run():

    model = tf.keras.Sequential([
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(1)
    ])

    model.compile(
        optimizer='adam',
        loss='mse',
        metrics=['mae']
    )

    model.fit(X_train, y_train, epochs=5)

    loss, mae = model.evaluate(X_test, y_test)

    mlflow.log_metric("mae", mae)
    mlflow.log_metric("loss", loss)

    mlflow.tensorflow.log_model(model, "model")