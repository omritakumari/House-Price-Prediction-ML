# House Price Prediction Using Machine Learning

## Project Overview
This project predicts house prices using Linear Regression from Scikit-Learn.

## Technologies Used
- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-Learn
- Joblib

## Dataset Features
- Area
- Bedrooms
- Bathrooms
- Age
- Price

The project uses a synthetic dataset containing 500 house records.

## Machine Learning Model
Linear Regression

## Model Evaluation
- Mean Squared Error: 37497533736.97
- Root Mean Squared Error: 193642.8
- R2 Score: 0.9943

## Training
- Training samples: 400
- Testing samples: 100
- Train-test split: 80:20

## Project Structure
- data/: Dataset and predictions
- models/: Trained machine learning model
- src/: Python source code
- visualizations/: Model prediction graph

## How to Run

Install dependencies:
pip install -r requirements.txt

Train the model:
python src/train_model.py

Generate visualization:
python src/visualize.py

## Output
The trained model predicts house prices based on property features.
