import os
import tensorflow as tf
import numpy as np
from monitor import log_prediction

# Print working directory (for debugging)
print("Current working directory:", os.getcwd())

# Get project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Build correct path to the model
model_path = os.path.join(BASE_DIR, "model", "recommendation_model.keras")

print("Model path:", model_path)

# Load the trained model
model = tf.keras.models.load_model(model_path)


def predict(user, movie):

    # Prepare input
    data = np.array([[user, movie]])

    # Make prediction
    prediction = model.predict(data)[0][0]

    # Log prediction
    log_prediction(user, movie, prediction)

    return prediction


if __name__ == "__main__":
    result = predict(1, 50)
    print("Prediction:", result)