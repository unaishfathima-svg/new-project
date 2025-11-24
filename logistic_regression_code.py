import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

# 1. Generate and preprocess dataset
X, y = make_classification(n_samples=150, n_features=5, n_classes=2, random_state=42)
X = (X - X.mean(axis=0)) / X.std(axis=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def train_logistic_regression(X, y, lr=0.1, epochs=1000):
    m, n = X.shape
    weights = np.zeros(n)
    bias = 0
    for _ in range(epochs):
        model = np.dot(X, weights) + bias
        predictions = sigmoid(model)
        error = predictions - y
        weights -= lr * np.dot(X.T, error) / m
        bias -= lr * np.sum(error) / m
    return weights, bias

weights, bias = train_logistic_regression(X_train, y_train)

def predict(X, weights, bias):
    return sigmoid(np.dot(X, weights) + bias) >= 0.5

y_pred = predict(X_test, weights, bias)
accuracy = np.mean(y_pred == y_test)
roc_auc = roc_auc_score(y_test, sigmoid(np.dot(X_test, weights) + bias))

clf = LogisticRegression()
clf.fit(X_train, y_train)
sk_y_pred = clf.predict(X_test)
sk_accuracy = accuracy_score(y_test, sk_y_pred)
sk_roc_auc = roc_auc_score(y_test, clf.predict_proba(X_test)[:, 1])
