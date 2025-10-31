# eda.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

def dataset_summary(df):
    """Display basic summary information about the dataset."""
    st.subheader("📋 Dataset Summary")
    st.write("**Shape:**", df.shape)
    st.write("**Column Names:**", df.columns.tolist())
    st.write("**Data Types:**")
    st.write(df.dtypes)
    st.write("**Missing Values:**")
    st.write(df.isnull().sum())
    st.write("**Basic Statistics:**")
    st.write(df.describe())


def correlation_heatmap(df):
    """Display correlation heatmap for numeric data."""
    st.subheader("🔥 Correlation Heatmap")
    numeric_df = df.select_dtypes(include=['int64', 'float64'])
    if numeric_df.shape[1] > 1:
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', ax=ax)
        st.pyplot(fig)
    else:
        st.warning("Not enough numeric columns for a correlation heatmap.")


def missing_value_visualization(df):
    import matplotlib.pyplot as plt
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        st.info("No missing values found.")
    else:
        fig, ax = plt.subplots(figsize=(10, 4))   # 👈 control figure size here
        missing.plot(kind='bar', ax=ax)
        ax.set_title("Missing Values Visualization")
        ax.set_xlabel("Columns")
        ax.set_ylabel("Missing Count")
        st.pyplot(fig)  # 👈 ensures Streamlit renders correctly


def column_distributions(df):
    """Show histogram/distribution for numeric columns."""
    st.subheader("📊 Column Distributions")
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    for col in numeric_cols:
        fig, ax = plt.subplots()
        sns.histplot(df[col].dropna(), kde=True, ax=ax)
        st.pyplot(fig)


def handle_missing_values(df):
    st.subheader("🧠 Missing Value Handling")
    st.write("Before Handling:", df.isnull().sum())

    option = st.selectbox(
        "Choose a strategy for missing values:",
        ["Mean", "Median", "Mode", "Drop Rows"]
    )

    if option == "Mean":
        df.fillna(df.mean(numeric_only=True), inplace=True)
    elif option == "Median":
        df.fillna(df.median(numeric_only=True), inplace=True)
    elif option == "Mode":
        for col in df.columns:
            df[col].fillna(df[col].mode()[0], inplace=True)
    elif option == "Drop Rows":
        df.dropna(inplace=True)

    st.success("✅ Missing values handled successfully!")
    st.write("After Handling:", df.isnull().sum())

    return df

def detect_outliers(df):
    st.subheader("⚠️ Outlier Detection (IQR Method)")
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        outliers = ((df[col] < (Q1 - 1.5 * IQR)) | (df[col] > (Q3 + 1.5 * IQR))).sum()
        st.write(f"**{col}:** {outliers} outliers")

def advanced_visualizations(df):
    st.subheader("📈 Advanced Visualizations")
    import seaborn as sns
    import matplotlib.pyplot as plt

    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    cat_cols = df.select_dtypes(include=['object']).columns

    if len(numeric_cols) >= 2:
        st.write("Pairplot of numeric columns:")
        fig = sns.pairplot(df[numeric_cols])
        st.pyplot(fig)

    if len(cat_cols) > 0:
        st.write("Count Plot of categorical columns:")
        for col in cat_cols:
            fig, ax = plt.subplots()
            sns.countplot(x=df[col], ax=ax)
            plt.xticks(rotation=45)
            st.pyplot(fig)




