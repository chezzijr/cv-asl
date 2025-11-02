"""
Static gesture classifier for fingerspelling recognition.

This module provides training and prediction for ASL fingerspelling
using Random Forest classifier on hand landmark features.
"""

import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from typing import Optional, Tuple, List
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


class StaticClassifier:
    """
    Random Forest classifier for static ASL gestures (fingerspelling).

    Features: 63-dimensional vectors from normalized hand landmarks
    Classes: A-Z letters + special gestures (space, delete, nothing)
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        random_state: int = 42
    ):
        """
        Initialize the static gesture classifier.

        Args:
            n_estimators: Number of trees in the forest.
            max_depth: Maximum depth of trees (None = unlimited).
            min_samples_split: Minimum samples required to split a node.
            random_state: Random seed for reproducibility.
        """
        self.classifier = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state,
            n_jobs=-1  # Use all CPU cores
        )

        self.labels: Optional[List[str]] = None
        self.is_trained = False
        self.feature_dim = 63

    def load_data(self, data_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load training data from CSV file.

        Args:
            data_path: Path to CSV file with collected samples.

        Returns:
            Tuple of (features, labels):
                - features: Array of shape (n_samples, 63)
                - labels: Array of shape (n_samples,)
        """
        df = pd.read_csv(data_path)

        # Extract labels
        labels = df['label'].values

        # Extract features (all columns except 'label' and 'timestamp')
        feature_cols = [col for col in df.columns
                       if col.startswith('feature_')]
        features = df[feature_cols].values

        print(f"Loaded {len(labels)} samples with {features.shape[1]} features")
        print(f"Classes: {sorted(set(labels))}")
        print(f"Samples per class:")
        for label in sorted(set(labels)):
            count = sum(labels == label)
            print(f"  {label}: {count}")

        return features, labels

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        test_size: float = 0.2,
        validate: bool = True
    ) -> dict:
        """
        Train the classifier.

        Args:
            X: Feature array of shape (n_samples, n_features).
            y: Label array of shape (n_samples,).
            test_size: Fraction of data to use for testing.
            validate: Whether to perform cross-validation.

        Returns:
            Dictionary with training metrics.
        """
        print("\nTraining Random Forest classifier...")

        # Store unique labels
        self.labels = sorted(list(set(y)))

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )

        print(f"Training set: {len(X_train)} samples")
        print(f"Test set: {len(X_test)} samples")

        # Train the model
        self.classifier.fit(X_train, y_train)
        self.is_trained = True

        # Evaluate on test set
        y_pred = self.classifier.predict(X_test)
        test_accuracy = accuracy_score(y_test, y_pred)

        print(f"\nTest Accuracy: {test_accuracy:.4f}")

        # Cross-validation
        cv_scores = None
        if validate:
            print("\nPerforming 5-fold cross-validation...")
            cv_scores = cross_val_score(
                self.classifier, X_train, y_train, cv=5, n_jobs=-1
            )
            print(f"CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

        # Classification report
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))

        # Feature importance
        feature_importance = self.classifier.feature_importances_
        top_features = np.argsort(feature_importance)[-10:][::-1]
        print("\nTop 10 most important features:")
        for idx in top_features:
            print(f"  Feature {idx}: {feature_importance[idx]:.4f}")

        return {
            'test_accuracy': test_accuracy,
            'cv_scores': cv_scores,
            'n_samples': len(X),
            'n_features': X.shape[1],
            'n_classes': len(self.labels)
        }

    def predict(
        self,
        features: np.ndarray,
        return_proba: bool = False
    ) -> Tuple[str, float]:
        """
        Predict the gesture for given features.

        Args:
            features: Feature vector of shape (63,) or (n_samples, 63).
            return_proba: Whether to return class probabilities.

        Returns:
            Tuple of (predicted_label, confidence):
                - predicted_label: Predicted class label
                - confidence: Prediction confidence (0-1)
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() or load() first.")

        # Ensure 2D array
        if features.ndim == 1:
            features = features.reshape(1, -1)

        # Predict
        predicted_label = self.classifier.predict(features)[0]

        # Get confidence (max probability)
        probabilities = self.classifier.predict_proba(features)[0]
        confidence = np.max(probabilities)

        if return_proba:
            # Return all class probabilities
            class_probs = {label: prob for label, prob in zip(self.labels, probabilities)}
            return predicted_label, confidence, class_probs

        return predicted_label, confidence

    def predict_batch(
        self,
        features: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict gestures for a batch of features.

        Args:
            features: Feature array of shape (n_samples, 63).

        Returns:
            Tuple of (predictions, confidences):
                - predictions: Array of predicted labels
                - confidences: Array of confidence scores
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() or load() first.")

        predictions = self.classifier.predict(features)
        probabilities = self.classifier.predict_proba(features)
        confidences = np.max(probabilities, axis=1)

        return predictions, confidences

    def save(self, filepath: str):
        """
        Save the trained model to disk.

        Args:
            filepath: Path to save the model (pickle file).
        """
        if not self.is_trained:
            raise ValueError("Cannot save untrained model.")

        model_data = {
            'classifier': self.classifier,
            'labels': self.labels,
            'feature_dim': self.feature_dim,
            'is_trained': self.is_trained
        }

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

        print(f"✓ Model saved to: {filepath}")

    def load(self, filepath: str):
        """
        Load a trained model from disk.

        Args:
            filepath: Path to the saved model file.
        """
        if not Path(filepath).exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")

        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)

        self.classifier = model_data['classifier']
        self.labels = model_data['labels']
        self.feature_dim = model_data['feature_dim']
        self.is_trained = model_data['is_trained']

        print(f"✓ Model loaded from: {filepath}")
        print(f"  Classes: {len(self.labels)}")
        print(f"  Feature dimension: {self.feature_dim}")


def train_model_from_csv(
    data_path: str,
    model_save_path: str = "models/static_classifier.pkl",
    test_size: float = 0.2
) -> StaticClassifier:
    """
    Convenience function to train a model from CSV data.

    Args:
        data_path: Path to CSV file with training data.
        model_save_path: Path to save the trained model.
        test_size: Fraction of data for testing.

    Returns:
        Trained StaticClassifier instance.
    """
    # Initialize classifier
    classifier = StaticClassifier(
        n_estimators=100,
        max_depth=None,
        min_samples_split=2
    )

    # Load data
    X, y = classifier.load_data(data_path)

    # Train
    metrics = classifier.train(X, y, test_size=test_size, validate=True)

    # Save model
    classifier.save(model_save_path)

    return classifier


if __name__ == "__main__":
    """Example usage for training a model."""
    import sys

    if len(sys.argv) < 2:
        print("Usage: python static_classifier.py <path_to_data.csv>")
        sys.exit(1)

    data_path = sys.argv[1]
    model_path = "models/static_classifier.pkl"

    print("Training ASL fingerspelling classifier...")
    classifier = train_model_from_csv(data_path, model_path)
    print("\nTraining complete!")
