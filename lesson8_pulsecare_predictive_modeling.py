# ==========================================
# Lesson 8: PulseCare Predictive Modeling
# ==========================================
# 1. Import required libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error


# ==========================================
# 2. Load the dataset
# ==========================================

df = pd.read_csv("PulseCare.csv")
print("Dataset loaded successfully.")
print("Dataset shape:", df.shape)
print(df.head())


# ==========================================
# 3. Explore the dataset
# ==========================================

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())


# ==========================================
# 4. Prepare classification data
# ==========================================

df["Target_Alert"] = df["Heart Rate Alert"].map({
    "ABNORMAL": 1,
    "NORMAL": 0
})

classification_features = [
    "SpO2 Level (%)",
    "Body Temperature (°C)",
    "Systolic Blood Pressure (mmHg)",
    "Diastolic Blood Pressure (mmHg)"
]

classification_data = df[
    classification_features + ["Target_Alert"]
].dropna()

X = classification_data[classification_features]
y = classification_data["Target_Alert"]

print("\nClassification data prepared.")
print("Total records:", len(classification_data))


# ==========================================
# 5. Split classification data
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# ==========================================
# 6. Feature scaling
# ==========================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeature scaling completed.")


# ==========================================
# 7. Train Logistic Regression
# ==========================================

model_class = LogisticRegression()

model_class.fit(X_train_scaled, y_train)

print("\nLogistic Regression model trained.")


# ==========================================
# 8. Classification prediction
# ==========================================

y_pred_class = model_class.predict(X_test_scaled)

print("\nClassification predictions:")
print(y_pred_class[:10])


# ==========================================
# 9. Evaluate classification model
# ==========================================

accuracy = accuracy_score(y_test, y_pred_class)

cm = confusion_matrix(
    y_test,
    y_pred_class,
    labels=[0, 1]
)

print("\nClassification Accuracy:", accuracy)

print("\nConfusion Matrix:")
print(cm)


# ==========================================
# 10. Prepare regression data
# ==========================================

regression_features = [
    "Heart Rate (bpm)",
    "Diastolic Blood Pressure (mmHg)",
    "Body Temperature (°C)"
]

regression_target = "Systolic Blood Pressure (mmHg)"

regression_data = df[
    regression_features + [regression_target]
].dropna()

X_reg = regression_data[regression_features]
y_reg = regression_data[regression_target]

print("\nRegression data prepared.")
print("Total records:", len(regression_data))


# ==========================================
# 11. Split regression data
# ==========================================

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg,
    y_reg,
    test_size=0.20,
    random_state=42
)

print("\nRegression training shape:", X_train_reg.shape)
print("Regression testing shape:", X_test_reg.shape)


# ==========================================
# 12. Train Linear Regression
# ==========================================

model_reg = LinearRegression()

model_reg.fit(X_train_reg, y_train_reg)

print("\nLinear Regression model trained.")


# ==========================================
# 13. Regression prediction
# ==========================================

y_pred_reg = model_reg.predict(X_test_reg)

print("\nRegression predictions:")
print(y_pred_reg[:10])


# ==========================================
# 14. Evaluate regression model
# ==========================================

r2 = r2_score(y_test_reg, y_pred_reg)

mse = mean_squared_error(y_test_reg, y_pred_reg)

print("\nR2 Score:", r2)

print("\nMean Squared Error:", mse)


# ==========================================
# 15. Validate the models
# ==========================================

assert set(y.unique()).issubset({0, 1})
assert len(y_pred_class) == len(y_test)
assert cm.shape == (2, 2)

assert len(y_pred_reg) == len(y_test_reg)
assert np.isfinite(r2)
assert np.isfinite(mse)
assert mse >= 0

print("\nAll validation checks passed successfully.")


# ==========================================
# 16. Final results
# ==========================================

print("\nPULSECARE MACHINE LEARNING RESULTS")
print("-----------------------------------")

print("\nClassification Model: Logistic Regression")
print("Accuracy:", round(accuracy, 4))
print("Confusion Matrix:")
print(cm)

print("\nRegression Model: Linear Regression")
print("R2 Score:", round(r2, 4))
print("Mean Squared Error:", round(mse, 4))


# ==========================================
# End of Lesson 8 Assignment
# ==========================================