# ML Model exposed via REST API

This project trains a Machine Learning classification model and exposes it through a REST API.

The model is trained using the Breast Cancer dataset from `scikit-learn` and predicts whether a tumor is **benign** or **malignant**.

The API is built using **FastAPI** and serves predictions through an HTTP endpoint.

## Tech Stack

* Python
* FastAPI
* scikit-learn
* NumPy
* Joblib
* Uvicorn

---

# Project Structure

```
ml-api-project
│
├── model
│   └── train.py        # trains the ML model
│
├── saved_model
│   └── model.pkl       # trained model
│
├── api
│   └── main.py         # REST API
│
├── requirements.txt
└── README.md
```

---

# Setup

Clone the repository:

```
git clone <repo-url>
cd ml-api-project
```

Create a virtual environment:

```
python -m venv venv
```

Activate the environment:

Linux / Mac

```
source venv/bin/activate
```

Windows

```
venv\Scripts\activate
```

Install dependencies:

```
pip install -r requirements.txt
```

---

# Train the Model

Run:

```
python model/train.py
```

This will train the model and save it to:

```
saved_model/model.pkl
```

---

# Run the API

Start the server:

```
uvicorn api.main:app --reload
```

The API will run at:

```
http://localhost:8000
```

Interactive API documentation:

```
http://localhost:8000/docs
```

---

# Prediction Endpoint

POST `/predict`

Example request:

```
curl -X POST "http://localhost:8000/predict" \
-H "Content-Type: application/json" \
-d '{
 "features":[
 14.2,20.3,90.1,1001,0.1,
 0.2,0.3,0.15,0.2,0.07,
 0.5,1.2,3.4,45,0.005,
 0.02,0.03,0.01,0.02,0.003,
 15.3,25.4,100.2,1200,0.15,
 0.3,0.4,0.2,0.3,0.08
 ]
}'
```

Example response:

```
{
 "prediction": "benign"
}
```

---

# Notes

* The model is trained using **Logistic Regression**.
* The API loads the trained model into memory when the server starts.
* Input data must contain **30 numerical features** corresponding to the dataset used during training.
