
from flask import *
import joblib
import pandas as pd

app = Flask(__name__)

saved_data = joblib.load("house_price_model.pkl")
model = saved_data["model"]
columns = saved_data["columns"]
known_locations = saved_data["known_locations"]


@app.route("/")
def home():
    return render_template("index.html", prediction=None)

@app.route("/predict", methods=["POST"])
def predict():
    area = request.form["area_type"]
    location = request.form["location"]
    size = int(request.form["size"])
    total_sqft = float(request.form["total_sqft"])
    bath = int(request.form["bath"])
    if location not in known_locations:
        location = "others"
    user_input = {
        "area_type": [area],
        "location": [location],
        "size": [size],
        "total_sqft": [total_sqft],
        "bath": [bath]
    }
    inputs = pd.DataFrame(user_input)
    inputs = pd.get_dummies(inputs, columns=["area_type"])
    inputs = pd.get_dummies(inputs, columns=["location"])
    inputs = inputs.reindex(columns=columns, fill_value=0)
    prediction = model.predict(inputs)[0]
    return render_template("index.html", prediction=round(prediction, 2))


if __name__ == "__main__":
    app.run(debug=True)
