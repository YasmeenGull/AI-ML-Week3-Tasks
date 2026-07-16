# main.py

import os

from sklearn.model_selection import train_test_split

from data_loader import load_dataset
from regression_model import train_regression_model
from prediction import predict_marks


def main():

    # Get dataset path
    current_folder = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_folder, "dataset.csv")

    # Load dataset
    df = load_dataset(file_path)

    # Features
    X = df[["StudyHours"]]

    # Target
    y = df["Marks"]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Train model
    model = train_regression_model(X_train, y_train)

    # Model Accuracy
    score = model.score(X_test, y_test)

    print("========== ML Week 3 ==========")
    print("Linear Regression Model")
    print("--------------------------------")

    hours = float(input("Enter Study Hours: "))

    prediction = predict_marks(model, hours)

    print("\n========== Prediction ==========")

    print(f"Predicted Marks : {prediction:.2f}")

    print(f"Model Score (R²): {score:.2f}")


if __name__ == "__main__":
    main()