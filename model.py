from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# Load dataset
iris = load_iris()
X, y = iris.data, iris.target

# Train model
model = RandomForestClassifier()
model.fit(X, y)

# Create models folder
os.makedirs("models", exist_ok=True)

# Save model
joblib.dump(model, "models/iris_model.pkl")

print("Model saved successfully!")