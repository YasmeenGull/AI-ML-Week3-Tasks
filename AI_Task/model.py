# model.py

from sklearn.tree import DecisionTreeClassifier


def train_model(X_train, y_train):
    """
    Train Decision Tree Classifier.
    """

    model = DecisionTreeClassifier(random_state=42)

    model.fit(X_train, y_train)

    return model