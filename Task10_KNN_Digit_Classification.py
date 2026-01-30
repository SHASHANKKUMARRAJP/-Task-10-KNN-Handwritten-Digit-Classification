# =========================================================
# Task 10: KNN – Handwritten Digit Classification
# =========================================================

import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# ---------------------------------------------------------
# Create outputs directory (FIX for FileNotFoundError)
# ---------------------------------------------------------
os.makedirs("outputs", exist_ok=True)

# ---------------------------------------------------------
# Load Digits Dataset
# ---------------------------------------------------------
digits = load_digits()

X = digits.data          # Features (64 pixels)
y = digits.target        # Labels (0–9)

print("Dataset loaded successfully")
print("X shape:", X.shape)
print("y shape:", y.shape)

# ---------------------------------------------------------
# Visualize Sample Digits
# ---------------------------------------------------------
plt.figure(figsize=(8, 4))
for i in range(5):
    plt.subplot(1, 5, i + 1)
    plt.imshow(digits.images[i], cmap="gray")
    plt.title(f"Label: {digits.target[i]}")
    plt.axis("off")

plt.savefig("outputs/sample_digits.png")
plt.show()

# ---------------------------------------------------------
# Train-Test Split
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------------------------------------
# Feature Scaling (IMPORTANT for KNN)
# ---------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------
# Train KNN Model (K = 3)
# ---------------------------------------------------------
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train_scaled, y_train)

y_pred = knn.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy with K=3:", accuracy)

# ---------------------------------------------------------
# Try Multiple K Values
# ---------------------------------------------------------
k_values = [3, 5, 7, 9]
accuracies = []

print("\nK Tuning Results:")
for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, preds)
    accuracies.append(acc)
    print(f"K = {k} --> Accuracy = {acc}")

# ---------------------------------------------------------
# Plot Accuracy vs K
# ---------------------------------------------------------
plt.figure(figsize=(6, 4))
plt.plot(k_values, accuracies, marker='o')
plt.xlabel("K Value")
plt.ylabel("Accuracy")
plt.title("Accuracy vs K in KNN")
plt.grid(True)

plt.savefig("outputs/accuracy_vs_k.png")
plt.show()

# ---------------------------------------------------------
# Confusion Matrix
# ---------------------------------------------------------
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)

disp.plot(cmap="Blues")
plt.title("Confusion Matrix - KNN Digit Classification")

plt.savefig("outputs/confusion_matrix.png")
plt.show()

# ---------------------------------------------------------
# Display 5 Test Images with Predictions
# ---------------------------------------------------------
plt.figure(figsize=(10, 4))
for i in range(5):
    plt.subplot(1, 5, i + 1)
    plt.imshow(X_test[i].reshape(8, 8), cmap="gray")
    plt.title(f"Predicted: {y_pred[i]}")
    plt.axis("off")

plt.savefig("outputs/sample_predictions.png")
plt.show()

print("\nTask 10 completed successfully!")
print("All outputs saved in the 'outputs' folder.")
