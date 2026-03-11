import pandas as pd

def load_data():
    data = pd.read_csv("data/movie_ratings_5000_rows.csv")
    return data

if __name__ == "__main__":
    df = load_data()
    print(df.head())