# 5.5-Project-Prescriptive-Analytics-and-Final-Project-Submission
# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset (update filename if needed)
df = pd.read_csv("hdi_data.csv")

# Convert categorical variables to dummy variables
df = pd.get_dummies(df, drop_first=True)

# Define features and target
X = df[[
    "Life expectancy at birth",
    "Expected years of schooling",
    "Mean years of schooling",
    "GNI per capita"
]]

y = df["HDI"]  # Make sure this matches your dataset column name

# Split dataset (70% training, 30% testing)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Create and train model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("=== Model Performance ===")
print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("R-squared:", r2)

# Feature importance (coefficients)
coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
}).sort_values(by="Coefficient", ascending=False)

print("\n=== Feature Importance ===")
print(coefficients)

import pandas as pd
import matplotlib.pyplot as plt

# Load dataset (update file name if needed)
df = pd.read_excel("2019_Happiness_Index_v4 (1).xlsx")

# Clean column names
df.columns = df.columns.str.strip()

# Rename for easier use
df.rename(columns={'Human Development Index (HDI)': 'HDI'}, inplace=True)

# Drop missing HDI values (safety)
df = df.dropna(subset=['HDI'])

# Copy dataset
df_intervention = df.copy()

# Calculate median HDI
median_hdi = df['HDI'].median()

# Filter countries below median
subset = df_intervention[df_intervention['HDI'] < median_hdi].copy()

# Apply interventions
subset['Life expectancy at birth'] *= 1.05
subset['Mean years of schooling'] += 1.5

# Prepare data for prediction
X = df.drop(columns=['HDI', 'Country'])
X_subset = subset.drop(columns=['HDI', 'Country'])

# Predict BEFORE intervention
df_intervention['Predicted_HDI_before'] = model.predict(X)

# Predict AFTER intervention
subset['Predicted_HDI_after'] = model.predict(X_subset)

# Merge results back
df_intervention.loc[subset.index, 'Predicted_HDI_after'] = subset['Predicted_HDI_after']

# Fill unchanged rows
df_intervention['Predicted_HDI_after'].fillna(df_intervention['Predicted_HDI_before'], inplace=True)

# Scatter plot
plt.figure()
plt.scatter(df_intervention['Predicted_HDI_before'],
            df_intervention['Predicted_HDI_after'])

plt.xlabel("HDI Before Intervention")
plt.ylabel("HDI After Intervention")
plt.title("Impact of Interventions on HDI")

plt.show()
