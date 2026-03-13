from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
import os

# 1 cargar dataset
data = load_breast_cancer()

X = data.data
y = data.target

# 2 separar entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3 crear modelo
model = LogisticRegression(max_iter=10000)

# 4 entrenar modelo
model.fit(X_train, y_train)

# 5 hacer predicciones
predictions = model.predict(X_test)

# 6 evaluar modelo
accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)

# 7 guardar modelo
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "..", "saved_model", "model.pkl")

os.makedirs(os.path.dirname(model_path), exist_ok=True)

joblib.dump(model, model_path)

print("Model saved at:", model_path)