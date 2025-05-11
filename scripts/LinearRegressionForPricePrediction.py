import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

housing_data = pd.read_csv('housing_data.csv')


housing_data = housing_data.dropna()


housing_data = pd.get_dummies(housing_data, columns=['Ocean proximity'])

dummy_cols = [col for col in housing_data.columns if col.startswith('Ocean proximity_')]
housing_data[dummy_cols] = housing_data[dummy_cols].astype(int)


X=housing_data.drop('Median house value', axis=1)
Y=housing_data['Median house value']

print(X.columns)

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
x_train_scaled = pd.DataFrame(scaler.fit_transform(x_train), columns=x_train.columns)
x_test_scaled = pd.DataFrame(scaler.transform(x_test), columns=x_test.columns)

from sklearn.linear_model import LinearRegression
linear_model = LinearRegression()
linear_model.fit(x_train_scaled, y_train)

print("Training_score:", linear_model.score(x_train_scaled, y_train))

predictors = x_train.columns
print(predictors)

coef = pd.Series(linear_model.coef_, predictors).sort_values()

print(coef)

y_pred = linear_model.predict(x_test_scaled)
df_pred_actual = pd.DataFrame({'Predicted': y_pred, 'Actual': y_test.reset_index(drop=True)})
print("\nSample predictions:\n", df_pred_actual.head(10))

from sklearn.metrics import r2_score
print("testing score:", r2_score(y_test, y_pred))

plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color='teal')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')  # Ideal fit line
plt.xlabel("Actual Median House Value")
plt.ylabel("Predicted Median House Value")
plt.title("Actual vs Predicted House Values")
plt.grid(True)
plt.tight_layout()
plt.show()

import numpy as np
import matplotlib.pyplot as plt

def sample_predictions(y_actual, y_pred, sample_size=2000, random_state=42):
    """Return a sample of actual and predicted values."""
    np.random.seed(random_state)
    indices = np.random.choice(len(y_actual), size=sample_size, replace=False)
    return y_actual.iloc[indices].reset_index(drop=True), pd.Series(y_pred[indices])

# 👉 Call the function to generate the sample before plotting
y_sample_actual, y_sample_pred = sample_predictions(y_test, y_pred)


# Sample predictions
y_sample_actual, y_sample_pred = sample_predictions(y_test, y_pred)

# Sort both by actual values
sorted_indices = y_sample_actual.argsort()
y_sample_actual_sorted = y_sample_actual.iloc[sorted_indices].reset_index(drop=True)
y_sample_pred_sorted = y_sample_pred.iloc[sorted_indices].reset_index(drop=True)

# Plot
plt.figure(figsize=(14, 6))
plt.plot(y_sample_actual_sorted, label='Actual', color='blue', linewidth=2)
plt.plot(y_sample_pred_sorted, label='Predicted', color='orange', linewidth=2)
plt.title("Line Plot of Sorted Actual vs Predicted Median House Values (Sample of 2000)")
plt.xlabel("Sorted Sample Index")
plt.ylabel("Median House Value")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


