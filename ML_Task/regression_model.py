# regression_model.py

from sklearn.linear_model import LinearRegression


def train_regression_model(X_train, y_train):
    """
    Train Linear Regression Model
    """

    model = LinearRegression()

    model.fit(X_train, y_train)

    return model