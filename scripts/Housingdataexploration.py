import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

housing_data = pd.read_csv('housing_data.csv')
print(housing_data.sample(5))


housing_data = housing_data.dropna()
print(housing_data.shape)

print(housing_data.describe())

print(housing_data['Ocean proximity'].unique())

plt.figure(figsize=(12, 8))
plt.scatter(housing_data['Total rooms'], housing_data['Median house value'])
plt.xlabel('Total rooms')
plt.ylabel('Median house value')
plt.title('Total rooms vs Median House Value')
plt.show()

plt.figure(figsize=(12, 8))
plt.scatter(housing_data['Housing median age'], housing_data['Median house value'])
plt.xlabel('Housing median age')
plt.ylabel('Median house value')
plt.title('Housing median age vs Median House Value')
plt.show()


#multiplied by 10k to reflect value in actual dollars
plt.figure(figsize=(12, 8))
plt.scatter(housing_data['Median income']*10000, housing_data['Median house value'])
plt.xlabel('Median income')
plt.ylabel('Median house value')
plt.title('Median income vs Median House Value')
plt.show()


housing_data_corr = housing_data.select_dtypes(include='number').corr()
print(housing_data_corr)

plt.figure(figsize=(10, 8))
sns.heatmap(housing_data_corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.show()