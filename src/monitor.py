import logging

logging.basicConfig(filename="logs/model.log", level=logging.INFO)

def log_prediction(user, movie, prediction):

    logging.info(f"user:{user} movie:{movie} prediction:{prediction}")