import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder

# Title
st.title("🏠 Housing Dataset - Random Forest Regressor")

# Load Dataset
data = pd.read_csv("data/housing.csv")

# Show Dataset
st.subheader("Dataset Preview")
st.write(data.head())

# Remove Missing Values
data = data.dropna()

# Encode Categorical Columns
label_encoder = LabelEncoder()

for column in data.select_dtypes(include=['object']).columns:
    data[column] = label_encoder.fit_transform(data[column])

# Select Target Column
target = st.selectbox(
    "Select Target Column",
    data.columns
)

# Features and Target
X = data.drop(target, axis=1)
y = data[target]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create Random Forest Regressor Model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train Model
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation Metrics
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# Display Results
st.subheader("Model Performance")

st.success(f"Mean Absolute Error: {mae:.2f}")

st.success(f"R2 Score: {r2:.2f}")

# Actual vs Predicted
results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})

st.subheader("Actual vs Predicted Values")
st.write(results.head(20))

# Feature Importance
st.subheader("Feature Importance")

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

st.bar_chart(
    importance_df.set_index("Feature")
)