import pandas as pd
import matplotlib.pyplot as plt
import os

# Load prediction results
data = pd.read_csv("data/predictions.csv")

os.makedirs("visualizations", exist_ok=True)

# Create graph
plt.figure(figsize=(9, 6))

plt.scatter(
    data["Actual Price"],
    data["Predicted Price"],
    alpha=0.7
)

plt.plot(
    [data["Actual Price"].min(), data["Actual Price"].max()],
    [data["Actual Price"].min(), data["Actual Price"].max()],
    linestyle="--"
)

plt.xlabel("Actual House Price (₹)")
plt.ylabel("Predicted House Price (₹)")
plt.title("Actual vs Predicted House Prices")
plt.grid(True)
plt.tight_layout()

plt.savefig("visualizations/actual_vs_predicted.png")
plt.show()

print("Visualization saved successfully!")
