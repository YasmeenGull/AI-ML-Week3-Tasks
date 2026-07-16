import pandas as pd


def make_prediction(model, study_hours):
    """
    Predict Pass or Fail.
    """

    input_data = pd.DataFrame(
        {"StudyHours": [study_hours]}
    )

    prediction = model.predict(input_data)

    return prediction[0]