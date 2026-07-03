"""
Project 2: Data Classification Using AI
DecodeLabs - Artificial Intelligence Track (Batch 2026)

Goal:
    Build a basic classification model using a small dataset (Iris flowers)
    and predict the species of a flower based on its measurements.

Architecture followed (IPO Framework from the task brief):
    INPUT   -> Load Iris dataset + Feature Scaling (StandardScaler)
    PROCESS -> Train-Test Split (80/20) + KNN Algorithm (K-Nearest Neighbors)
    OUTPUT  -> Confusion Matrix + Accuracy + F1 Score

Key Requirements covered:
    - Load and understand a dataset (Iris: 150 samples, 3 classes, 4 features)
    - Split data into training and testing sets
    - Apply a simple classification algorithm (KNN)
    - Evaluate the model beyond plain accuracy (confusion matrix, F1 score)
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    f1_score,
)


def load_and_understand_data():
    """
    PHASE 1 (INPUT): Load the Iris dataset and print a quick summary
    so we understand what we're working with before training anything.
    """
    iris = load_iris()
    X = iris.data          # features: sepal length/width, petal length/width
    y = iris.target        # labels: 0=Setosa, 1=Versicolor, 2=Virginica

    print("=" * 55)
    print(" DATASET OVERVIEW: Iris Flower Dataset")
    print("=" * 55)
    print(f"Samples          : {X.shape[0]}")
    print(f"Features         : {X.shape[1]} -> {iris.feature_names}")
    print(f"Classes          : {len(iris.target_names)} -> {list(iris.target_names)}")
    print()

    return X, y, iris.target_names


def preprocess_and_split(X, y, test_size=0.2, random_state=42):
    """
    PHASE 2a (INPUT continued -> PROCESS): Scale the features and split
    into training/testing sets. Scaling matters because KNN is
    distance-based - features on different scales would unfairly bias it.
    """
    # Split BEFORE scaling to avoid leaking test data info into the scaler
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, shuffle=True, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)   # learn + apply scaling on train
    X_test_scaled = scaler.transform(X_test)         # only apply on test (no leakage)

    print(f"Training samples : {X_train_scaled.shape[0]}")
    print(f"Testing samples  : {X_test_scaled.shape[0]}")
    print()

    return X_train_scaled, X_test_scaled, y_train, y_test


def train_model(X_train, y_train, n_neighbors=5):
    """
    PHASE 2b (PROCESS): Train a K-Nearest Neighbors classifier.
    KNN classifies a new point by majority vote among its 'k' closest
    neighbors in the training data.
    """
    model = KNeighborsClassifier(n_neighbors=n_neighbors)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test, class_names):
    """
    PHASE 3 (OUTPUT): Evaluate the trained model using multiple metrics.
    Accuracy alone can be misleading, so we also look at the confusion
    matrix and F1 score (harmonic mean of precision & recall).
    """
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    cm = confusion_matrix(y_test, predictions)
    f1 = f1_score(y_test, predictions, average="macro")
    report = classification_report(y_test, predictions, target_names=class_names)

    print("=" * 55)
    print(" MODEL EVALUATION")
    print("=" * 55)
    print(f"Accuracy       : {accuracy * 100:.2f}%")
    print(f"F1 Score (avg) : {f1:.3f}")
    print()
    print("Confusion Matrix:")
    print(cm)
    print()
    print("Classification Report:")
    print(report)

    return accuracy, cm, f1


def predict_new_sample(model, scaler, class_names, sample):
    """
    Bonus: Predict the species of a brand-new flower measurement,
    to show the model working on unseen real-world data.
    """
    sample_scaled = scaler.transform([sample])
    prediction = model.predict(sample_scaled)[0]
    print("=" * 55)
    print(" PREDICTION ON NEW DATA")
    print("=" * 55)
    print(f"Input measurements : {sample}")
    print(f"Predicted species  : {class_names[prediction]}")


def main():
    # INPUT
    X, y, class_names = load_and_understand_data()

    # Fit scaler separately here too so we can reuse it for new predictions
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True, stratify=y
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    print(f"Training samples : {X_train.shape[0]}")
    print(f"Testing samples  : {X_test.shape[0]}")
    print()

    # PROCESS
    model = train_model(X_train, y_train, n_neighbors=5)

    # OUTPUT
    evaluate_model(model, X_test, y_test, class_names)

    # Bonus: try the model on a brand-new (unseen) flower sample
    new_flower = [5.1, 3.5, 1.4, 0.2]  # typical Setosa measurements
    predict_new_sample(model, scaler, class_names, new_flower)


if __name__ == "__main__":
    main()
