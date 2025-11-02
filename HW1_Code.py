# HW1_Code.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("Heart_Failure.csv")

# Assume 'HeartDisease' is the last column and label
X = df.drop(columns=['HeartDisease'])
y = df['HeartDisease']

# Step 1: Split into training (72%), validation (8%), test (20%)
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.10, random_state=42, stratify=y_temp)

# Step 2: Train KNN models with k = 3, 9, 21
k_values = [3, 9, 21]
validation_accuracies = {}

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    y_pred_val = model.predict(X_val)
    acc = accuracy_score(y_val, y_pred_val)
    validation_accuracies[k] = acc
    print(f"Validation Accuracy for K={k}: {acc:.4f}")

# Step 3: Select best K
best_k = max(validation_accuracies, key=validation_accuracies.get)
print(f"\nBest K based on validation accuracy: {best_k}")

# Step 4: Train best K on combined training + validation
X_train_val = pd.concat([X_train, X_val])
y_train_val = pd.concat([y_train, y_val])

final_model = KNeighborsClassifier(n_neighbors=best_k)
final_model.fit(X_train_val, y_train_val)

# Step 5: Test Accuracy
y_pred_test = final_model.predict(X_test)
test_accuracy = accuracy_score(y_test, y_pred_test)
print(f"Test Accuracy with K={best_k}: {test_accuracy:.4f}")

# Step 6: K-Means Clustering (2 clusters) on all feature data
kmeans = KMeans(n_clusters=2, random_state=42)
clusters = kmeans.fit_predict(X)

# Step 7: Visualization (MaxHR vs Age)
plt.figure(figsize=(8, 6))
scatter = plt.scatter(df['MaxHR'], df['Age'], c=clusters, cmap='viridis', alpha=0.7)
plt.xlabel("MaxHR")
plt.ylabel("Age")
plt.title("K-Means Clustering (2 Clusters) on MaxHR vs Age")
plt.grid(True)
plt.savefig("cluster_plot.png")  # Save the plot for Word document
plt.show()
