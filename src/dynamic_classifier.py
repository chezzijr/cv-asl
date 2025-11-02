"""
Dynamic gesture classifier for word-level sign recognition.

This module provides training and prediction for ASL word-level signs
using LSTM/GRU neural networks on temporal hand landmark sequences.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from pathlib import Path
from typing import Optional, List, Tuple
import json


class DynamicClassifier:
    """
    LSTM/GRU classifier for dynamic ASL gestures (word-level signs).

    Features: Sequences of hand landmarks over time
    Classes: Common ASL words and phrases
    """

    def __init__(
        self,
        sequence_length: int = 30,
        feature_dim: int = 63,
        lstm_units: int = 128,
        dropout_rate: float = 0.3,
        model_type: str = 'lstm'
    ):
        """
        Initialize the dynamic gesture classifier.

        Args:
            sequence_length: Number of frames in each sequence.
            feature_dim: Dimension of features per frame (63 for landmarks).
            lstm_units: Number of units in LSTM/GRU layers.
            dropout_rate: Dropout rate for regularization.
            model_type: 'lstm', 'gru', or 'bilstm'.
        """
        self.sequence_length = sequence_length
        self.feature_dim = feature_dim
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.model_type = model_type

        self.model: Optional[keras.Model] = None
        self.labels: Optional[List[str]] = None
        self.is_trained = False

    def build_model(self, num_classes: int):
        """
        Build the neural network architecture.

        Args:
            num_classes: Number of output classes (words).
        """
        model = keras.Sequential(name=f"ASL_{self.model_type}_classifier")

        # Input layer
        model.add(layers.Input(shape=(self.sequence_length, self.feature_dim)))

        # First recurrent layer
        if self.model_type == 'lstm':
            model.add(layers.LSTM(
                self.lstm_units,
                return_sequences=True,
                name='lstm_1'
            ))
        elif self.model_type == 'gru':
            model.add(layers.GRU(
                self.lstm_units,
                return_sequences=True,
                name='gru_1'
            ))
        elif self.model_type == 'bilstm':
            model.add(layers.Bidirectional(
                layers.LSTM(self.lstm_units, return_sequences=True),
                name='bilstm_1'
            ))

        model.add(layers.Dropout(self.dropout_rate))

        # Second recurrent layer
        if self.model_type == 'lstm':
            model.add(layers.LSTM(self.lstm_units // 2, name='lstm_2'))
        elif self.model_type == 'gru':
            model.add(layers.GRU(self.lstm_units // 2, name='gru_2'))
        elif self.model_type == 'bilstm':
            model.add(layers.Bidirectional(
                layers.LSTM(self.lstm_units // 2),
                name='bilstm_2'
            ))

        model.add(layers.Dropout(self.dropout_rate))

        # Dense layers
        model.add(layers.Dense(64, activation='relu', name='dense_1'))
        model.add(layers.Dropout(self.dropout_rate / 2))

        # Output layer
        model.add(layers.Dense(num_classes, activation='softmax', name='output'))

        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        self.model = model
        return model

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 50,
        batch_size: int = 32,
        verbose: int = 1
    ) -> keras.callbacks.History:
        """
        Train the classifier.

        Args:
            X_train: Training sequences (n_samples, seq_len, features).
            y_train: Training labels (n_samples,).
            X_val: Validation sequences (optional).
            y_val: Validation labels (optional).
            epochs: Number of training epochs.
            batch_size: Batch size for training.
            verbose: Verbosity level (0, 1, or 2).

        Returns:
            Training history object.
        """
        # Store labels
        self.labels = sorted(list(set(y_train)))
        num_classes = len(self.labels)

        # Create label mapping
        label_to_idx = {label: idx for idx, label in enumerate(self.labels)}

        # Convert string labels to integers if needed
        if isinstance(y_train[0], str):
            y_train_encoded = np.array([label_to_idx[label] for label in y_train])
            if y_val is not None:
                y_val_encoded = np.array([label_to_idx[label] for label in y_val])
            else:
                y_val_encoded = None
        else:
            y_train_encoded = y_train
            y_val_encoded = y_val

        # Build model if not already built
        if self.model is None:
            self.build_model(num_classes)

        print(f"\nTraining {self.model_type.upper()} model...")
        print(f"Training samples: {len(X_train)}")
        print(f"Classes: {num_classes}")
        print(f"Model architecture:")
        self.model.summary()

        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss' if X_val is not None else 'loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6
            )
        ]

        # Train
        validation_data = (X_val, y_val_encoded) if X_val is not None else None

        history = self.model.fit(
            X_train,
            y_train_encoded,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose
        )

        self.is_trained = True

        return history

    def predict(
        self,
        sequence: np.ndarray,
        return_proba: bool = False
    ) -> Tuple[str, float]:
        """
        Predict the word/gesture for a sequence.

        Args:
            sequence: Input sequence (seq_len, features) or (1, seq_len, features).
            return_proba: Whether to return class probabilities.

        Returns:
            Tuple of (predicted_label, confidence).
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() or load() first.")

        # Ensure 3D array (batch, seq_len, features)
        if sequence.ndim == 2:
            sequence = sequence.reshape(1, self.sequence_length, self.feature_dim)

        # Predict
        predictions = self.model.predict(sequence, verbose=0)
        predicted_idx = np.argmax(predictions[0])
        confidence = predictions[0][predicted_idx]

        predicted_label = self.labels[predicted_idx]

        if return_proba:
            class_probs = {label: prob for label, prob in zip(self.labels, predictions[0])}
            return predicted_label, confidence, class_probs

        return predicted_label, confidence

    def predict_batch(
        self,
        sequences: np.ndarray
    ) -> Tuple[List[str], np.ndarray]:
        """
        Predict gestures for a batch of sequences.

        Args:
            sequences: Batch of sequences (n_samples, seq_len, features).

        Returns:
            Tuple of (predictions, confidences).
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() or load() first.")

        predictions = self.model.predict(sequences, verbose=0)
        predicted_indices = np.argmax(predictions, axis=1)
        confidences = np.max(predictions, axis=1)

        predicted_labels = [self.labels[idx] for idx in predicted_indices]

        return predicted_labels, confidences

    def save(self, model_dir: str):
        """
        Save the trained model.

        Args:
            model_dir: Directory to save model files.
        """
        if not self.is_trained:
            raise ValueError("Cannot save untrained model.")

        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)

        # Save Keras model
        model_path = model_dir / "dynamic_model.keras"
        self.model.save(model_path)

        # Save metadata
        metadata = {
            'labels': self.labels,
            'sequence_length': self.sequence_length,
            'feature_dim': self.feature_dim,
            'lstm_units': self.lstm_units,
            'dropout_rate': self.dropout_rate,
            'model_type': self.model_type,
            'num_classes': len(self.labels)
        }

        metadata_path = model_dir / "dynamic_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"✓ Model saved to: {model_dir}")

    def load(self, model_dir: str):
        """
        Load a trained model.

        Args:
            model_dir: Directory containing model files.
        """
        model_dir = Path(model_dir)

        # Load metadata
        metadata_path = model_dir / "dynamic_metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

        with open(metadata_path, 'r') as f:
            metadata = json.load(f)

        self.labels = metadata['labels']
        self.sequence_length = metadata['sequence_length']
        self.feature_dim = metadata['feature_dim']
        self.lstm_units = metadata['lstm_units']
        self.dropout_rate = metadata['dropout_rate']
        self.model_type = metadata['model_type']

        # Load Keras model
        model_path = model_dir / "dynamic_model.keras"
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        self.model = keras.models.load_model(model_path)
        self.is_trained = True

        print(f"✓ Model loaded from: {model_dir}")
        print(f"  Classes: {len(self.labels)}")
        print(f"  Sequence length: {self.sequence_length}")
        print(f"  Model type: {self.model_type}")


def create_dummy_dataset(
    num_samples: int = 100,
    num_classes: int = 5,
    sequence_length: int = 30,
    feature_dim: int = 63
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create a dummy dataset for testing (placeholder until real data available).

    Args:
        num_samples: Number of samples to generate.
        num_classes: Number of classes.
        sequence_length: Length of sequences.
        feature_dim: Feature dimension.

    Returns:
        Tuple of (X, y) arrays.
    """
    X = np.random.randn(num_samples, sequence_length, feature_dim).astype(np.float32)
    y = np.random.randint(0, num_classes, size=num_samples)

    return X, y


if __name__ == "__main__":
    """Example usage for testing the model."""

    print("Creating dummy dataset for testing...")
    X_train, y_train = create_dummy_dataset(num_samples=200, num_classes=5)
    X_val, y_val = create_dummy_dataset(num_samples=50, num_classes=5)

    print("\nInitializing classifier...")
    classifier = DynamicClassifier(
        sequence_length=30,
        feature_dim=63,
        lstm_units=128,
        model_type='lstm'
    )

    print("\nTraining model...")
    history = classifier.train(
        X_train, y_train,
        X_val, y_val,
        epochs=5,  # Short for testing
        batch_size=32
    )

    print("\nTesting prediction...")
    test_sequence = X_val[0]
    prediction, confidence = classifier.predict(test_sequence)
    print(f"Predicted: {prediction} (confidence: {confidence:.2f})")

    print("\nSaving model...")
    classifier.save("models/dynamic_test")

    print("\nLoading model...")
    classifier2 = DynamicClassifier()
    classifier2.load("models/dynamic_test")

    print("\nTest complete!")
