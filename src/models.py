"""
This module provides the framework for machine learning models used
in classifying pixels from hyperspectral images.

Supported models:
    - SVM
    - KNN
    - Random Forest Classifier

CUDA support is enabled where applicable.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split

class Model:
    def __init__(self, data, mask, model_type="knn", random_state=42, cuda=False, n_jobs=-1):
        """
        Initialize the classification model.

        Args:
            data (ndarray): Hyperspectral data (samples x bands).
            mask (ndarray): Ground truth labels (samples, ).
            model_type (str): Type of classifier ('svm', 'knn', 'random_forest').
            random_state (int): Random seed.
            cuda (bool): Enable CUDA processing if available.
            n_jobs (int): Number of parallel jobs (-1 uses all cores).
        """
        self.data = data
        self.mask = mask
        self.model_type = model_type.lower()
        self.random_state = random_state
        self.cuda = cuda and torch.cuda.is_available()  # Only enable if available
        self.n_jobs = n_jobs  # Parallelization for compatible scikit-learn models

        self._check_valid_model()
        self.model = self._initialize_model()

    def _check_valid_model(self):
        supported = ['svm', 'knn', 'random_forest']
        if self.model_type not in supported:
            raise ValueError(f"Unsupported model type '{self.model_type}'. Supported models: {supported}")

    def _initialize_model(self):
        if self.model_type == "svm":
            model = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=self.random_state)
        elif self.model_type == "knn":
            # Parallelize neighbor search
            model = KNeighborsClassifier(n_neighbors=3, n_jobs=self.n_jobs)
        elif self.model_type == "random_forest":
            # Parallelize tree building
            model = RandomForestClassifier(n_estimators=100, random_state=self.random_state, n_jobs=self.n_jobs)
        return model

    def train_and_evaluate(self, test_size=0.2):
        """
        Train the model and evaluate it.

        Args:
            test_size (float): Proportion of data for testing.

        Returns:
            dict: Dictionary containing evaluation metrics.
        """
        X_train, X_test, y_train, y_test = train_test_split(
            self.data, self.mask, test_size=test_size, random_state=self.random_state, stratify=self.mask)

        if self.cuda:
            print("CUDA requested, but not applicable for scikit-learn models. Skipping CUDA.")

        # Train model (parallelized if supported)
        self.model.fit(X_train, y_train)

        # Predict in batches if GPU/large dataset, here sklearn uses n_jobs internally
        predictions = self.model.predict(X_test)

        acc = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions, average='weighted', zero_division=0)
        precision = precision_score(y_test, predictions, average='weighted', zero_division=0)
        recall = recall_score(y_test, predictions, average='weighted', zero_division=0)
        cm = confusion_matrix(y_test, predictions)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot()

        print(f"Accuracy: {acc:.4f} | F1: {f1:.4f} | Precision: {precision:.4f} | Recall: {recall:.4f}")

        return {
            "accuracy": acc,
            "f1": f1,
            "precision": precision,
            "recall": recall
        }, y_test, predictions

    def plot_confusion_matrix(self, y_true, y_pred, save_path=None):
        """
        Plot and optionally save confusion matrix.

        Args:
            y_true (ndarray): True labels.
            y_pred (ndarray): Predicted labels.
            save_path (str, optional): Path to save figure.
        """
        # Get full set of classes from full dataset
        labels = np.unique(self.mask)

        cm = confusion_matrix(y_true, y_pred, labels=labels)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)

        fig, ax = plt.subplots(figsize=(8, 8))
        disp.plot(ax=ax, cmap='Blues', colorbar=False)
        plt.title(f"Confusion Matrix ({self.model_type.upper()})")

        if save_path:
            plt.savefig(save_path)
            print(f"Confusion matrix saved to {save_path}")
        else:
            plt.show()
