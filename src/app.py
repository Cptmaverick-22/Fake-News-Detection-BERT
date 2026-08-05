import os
from flask import Flask, request, jsonify

from inference.predict import FakeNewsPredictor


app = Flask(__name__)


predictor = FakeNewsPredictor()



@app.route("/")
def home():

    return {
        "message": "Fake News Detection API is running"
    }



@app.route(
    "/predict",
    methods=["POST"]
)
def predict():

    data = request.get_json()


    if "news" not in data:

        return jsonify(
            {
                "error": "Missing news text"
            }
        ), 400



    result = predictor.predict(
        data["news"]
    )


    return jsonify(
        {
            "prediction": result["prediction"],
            "confidence": result["confidence"]
        }
    )



if __name__ == "__main__":

    port = int(
        os.environ.get(
            "PORT",
            5000
        )
    )

    app.run(
        host="0.0.0.0",
        port=port
    )