import os
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
data = pd.read_csv("data/house_prices.csv")

# Features and target
X = data[["Area", "Bedrooms", "Bathrooms", "Age"]]
y = data["Price"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nMODEL TRAINING COMPLETED!")
print("----------------------------")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Mean Squared Error:", round(mse, 2))
print("Root Mean Squared Error:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/house_price_model.pkl")

# Save predictions
results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})
results.to_csv("data/predictions.csv", index=False)

# Test prediction
sample = pd.DataFrame({
    "Area": [2000],
    "Bedrooms": [3],
    "Bathrooms": [2],
    "Age": [5]
})

prediction = model.predict(sample)

print("\nSample House Prediction:")
print("Predicted Price: ₹", round(prediction[0], 2))
print("\nModel and predictions saved successfully!")
