import pandas as pd
import numpy as np

# 1. Load the dataset
data = pd.read_csv("house_price.csv")

print("First 5 rows:")
print(data.head())

# 2. Prepare input features (X) and target (y)
X = data[["area_sqft", "bedrooms", "bathrooms", "age_years", "distance_km"]].values
y = data["price_lakh"].values

# 3. Split data into training and testing data
np.random.seed(42)
indices = np.random.permutation(len(X))

train_size = int(0.80 * len(X))

train_indices = indices[:train_size]
test_indices = indices[train_size:]

X_train = X[train_indices]
X_test = X[test_indices]

y_train = y[train_indices]
y_test = y[test_indices]

# 4. Add a column of 1s for the intercept
X_train_with_intercept = np.column_stack(
    [np.ones(len(X_train)), X_train]
)

# 5. Train Linear Regression using the Normal Equation
coefficients = np.linalg.pinv(
    X_train_with_intercept.T @ X_train_with_intercept
) @ X_train_with_intercept.T @ y_train

# 6. Predict test values
X_test_with_intercept = np.column_stack(
    [np.ones(len(X_test)), X_test]
)

y_pred = X_test_with_intercept @ coefficients

# 7. Calculate MAE
mae = np.mean(np.abs(y_test - y_pred))

# 8. Calculate RMSE
rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))

# 9. Calculate R-squared
ss_res = np.sum((y_test - y_pred) ** 2)
ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)

r2 = 1 - (ss_res / ss_tot)

# 10. Display results
print("\n--- MODEL RESULTS ---")
print(f"MAE  : {mae:.2f} lakh")
print(f"RMSE : {rmse:.2f} lakh")
print(f"R²   : {r2:.4f}")

# 11. Example prediction
new_house = np.array([[1, 1500, 3, 2, 5, 8]])

predicted_price = new_house @ coefficients

print(
    f"\nEstimated price for the new house: "
    f"{predicted_price[0]:.2f} lakh"
)