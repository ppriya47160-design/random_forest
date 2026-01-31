# Random Forest Classification - Customer Churn Prediction

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

# -----------------------------
# Step 1: Load datasets
# -----------------------------
train_data = pd.read_csv("churn-bigml-80.csv")
test_data = pd.read_csv("churn-bigml-20.csv")

print("Training Shape:", train_data.shape)
print("Testing Shape:", test_data.shape)

# -----------------------------
# Step 2: Convert target to binary
# -----------------------------
train_data["Churn"] = train_data["Churn"].map({True: 1, False: 0})
test_data["Churn"] = test_data["Churn"].map({True: 1, False: 0})

# -----------------------------
# Step 3: Drop non-numeric columns
# -----------------------------
cols_to_drop = ["State", "Area code", "International plan", "Voice mail plan"]

for col in cols_to_drop:
    if col in train_data.columns:
        train_data.drop(col, axis=1, inplace=True)
        test_data.drop(col, axis=1, inplace=True)

# -----------------------------
# Step 4: Features & target
# -----------------------------
X_train = train_data.drop("Churn", axis=1)
y_train = train_data["Churn"]

X_test = test_data.drop("Churn", axis=1)
y_test = test_data["Churn"]

# -----------------------------
# Step 5: Feature scaling
# -----------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# Step 6: Hyperparameter tuning
# -----------------------------
param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5]
}

rf = RandomForestClassifier(random_state=42)

grid_search = GridSearchCV(
    rf,
    param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

print("\nBest Parameters:")
print(grid_search.best_params_)

# -----------------------------
# Step 7: Cross-validation score
# -----------------------------
cv_scores = cross_val_score(
    best_model,
    X_train,
    y_train,
    cv=5,
    scoring="f1"
)

print("\nCross-validation F1 scores:", cv_scores)
print("Mean CV F1-score:", cv_scores.mean())

# -----------------------------
# Step 8: Evaluate on test set
# -----------------------------
y_pred = best_model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# -----------------------------
# Step 9: Feature Importance
# -----------------------------
importances = best_model.feature_importances_

feature_names = train_data.drop("Churn", axis=1).columns

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

print("\nTop Important Features:")
print(importance_df.head(10))

# -----------------------------
# Step 10: Plot Feature Importance
# -----------------------------
plt.figure(figsize=(10, 6))
plt.barh(
    importance_df["Feature"].head(10)[::-1],
    importance_df["Importance"].head(10)[::-1]
)
plt.xlabel("Importance Score")
plt.title("Top 10 Feature Importances - Random Forest")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.close()

print("\nFeature importance plot saved as 'feature_importance.png'")
