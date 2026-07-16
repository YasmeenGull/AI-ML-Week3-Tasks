# main.py

import os
from sklearn.model_selection import train_test_split

from data_loader import load_dataset
from model import train_model
from predictor import make_prediction


def main():

    # Get dataset path
    current_folder = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_folder, "dataset.csv")

    # Load dataset
    df = load_dataset(file_path)

    # Features (Input)
    X = df[["StudyHours"]]

    # Target (Output)
    y = df["Pass"]

    # Split dataset into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Train model
    model = train_model(X_train, y_train)

    print("========== AI Week 3 ==========")
    print("Machine Learning - Decision Tree")
    print("--------------------------------")

    hours = float(input("Enter Study Hours: "))

    prediction = make_prediction(model, hours)

    print("\n========== Prediction ==========")

    if prediction == 1:
        print("Result : PASS")
    else:
        print("Result : FAIL")


if __name__ == "__main__":
    main()