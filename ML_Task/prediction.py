import pandas as pd


def predict_marks(model, study_hours):
    """
    Predict marks based on study hours.
    """

    input_data = pd.DataFrame(
        {"StudyHours": [study_hours]}
    )

    prediction = model.predict(input_data)

    return prediction[0]