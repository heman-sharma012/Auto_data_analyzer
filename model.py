import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, r2_score
from pandas.api.types import is_numeric_dtype

def auto_model(df):
    st.subheader("🤖 Auto ML Model Trainer")

    # --- Step 0: select target ---
    target_col = st.selectbox("Select Target Column", df.columns)
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # --- Step 1: Clean target ---
    # Convert numeric-like strings with commas to numeric
    y = pd.to_numeric(y.astype(str).str.replace(',', ''), errors='coerce')
    # Fill NaN: mean for numeric
    if is_numeric_dtype(y):
        y = y.fillna(y.mean())
    else:
        y = y.fillna(y.mode()[0])

    # --- Step 2: Clean features ---
    for col in X.columns:
        # Numeric-like columns
        if is_numeric_dtype(X[col]):
            X[col] = pd.to_numeric(X[col].astype(str).str.replace(',', ''), errors='coerce')
            X[col] = X[col].fillna(X[col].mean())
        else:
            # Categorical columns
            X[col] = X[col].astype(str)  # Ensure object type
            X[col] = X[col].replace(['nan','NaN','None'], pd.NA)  # Convert string NaN to actual NaN
            X[col] = X[col].fillna(X[col].mode()[0])

    # Convert categorical variables to dummy variables
    X = pd.get_dummies(X, drop_first=True)

    # Ensure no NaN remains in features
    X = X.fillna(0)

    # --- Step 3: Detect task type ---
    if is_numeric_dtype(y):
        unique_ratio = y.nunique() / len(y)
        if unique_ratio > 0.05 or y.nunique() > 10:
            task_type = "regression"
        else:
            task_type = "classification"
    else:
        task_type = "classification"

    # --- Step 4: Split dataset ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # --- Step 5: Train model ---
    if task_type == "classification":
        st.write("🧩 Detected Classification Task")
        model = RandomForestClassifier(random_state=42)
    else:
        st.write("📈 Detected Regression Task")
        model = RandomForestRegressor(random_state=42)

    # Extra check: fill any remaining NaN in y_train
    if y_train.isnull().sum() > 0:
        st.warning(f"⚠️ {y_train.isnull().sum()} NaN found in training target, filling...")
        if task_type == "regression":
            y_train = y_train.fillna(y_train.mean())
        else:
            y_train = y_train.fillna(y_train.mode()[0])

    model.fit(X_train, y_train)

    # --- Step 6: Evaluate model ---
    preds = model.predict(X_test)
    if task_type == "classification":
        acc = accuracy_score(y_test, preds)
        st.success(f"✅ Model Accuracy: {acc:.3f}")
    else:
        r2 = r2_score(y_test, preds)
        st.success(f"✅ Model R² Score: {r2:.3f}")

    # --- Step 7: Feature importance ---
    st.write("### 🔍 Top Feature Importances")
    importance_df = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.feature_importances_
    }).sort_values(by="Importance", ascending=False).head(10)
    st.dataframe(importance_df)
