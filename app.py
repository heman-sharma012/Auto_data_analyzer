# app.py
import streamlit as st
import preprocess
import EDA
import model

st.set_page_config(page_title="Auto Data Analyzer", layout="wide")

st.sidebar.title("📂 Upload CSV File")

# Upload CSV file
uploaded_file = st.sidebar.file_uploader("Choose a CSV file", type=["csv"])

if uploaded_file is not None:
    # Save uploaded file
    file_path = preprocess.save_uploaded_file(uploaded_file)
    df = preprocess.load_csv(file_path)

    st.sidebar.markdown("### ⚡ Actions")
    show_data = st.sidebar.button("Show Dataset")
    show_missing = st.sidebar.button("Show Missing Values")
    show_eda = st.sidebar.button("Show EDA")
    handling_missing_value = st.sidebar.checkbox("Handle Missing Values")
    detect_outliers=st.sidebar.checkbox("detect outliers")
    advanced_visualization=st.sidebar.checkbox("advanced visualization ")

    auto_model_trainer = st.sidebar.checkbox("auto model trainer")


    # --- Show full dataset ---
    if show_data:
        st.subheader("📊 Full Dataset")
        st.dataframe(df)
        st.write(f"**Total Rows:** {df.shape[0]} | **Total Columns:** {df.shape[1]}")

    # --- Show missing values ---
    if show_missing:
        st.subheader("❌ Missing Values Visualization")
        EDA.missing_value_visualization(df)

    # --- Show EDA ---
    if show_eda:
        st.subheader("🔍 Exploratory Data Analysis")
        st.markdown("### Dataset Summary")
        EDA.dataset_summary(df)

        st.markdown("### Correlation Heatmap")
        EDA.correlation_heatmap(df)

        st.markdown("### Column Distributions")
        EDA.column_distributions(df)
    if handling_missing_value:
        st.subheader("handling missing values")
        EDA.handle_missing_values(df)
    if  detect_outliers:
        st.subheader("handling outliers")
        EDA. detect_outliers(df)
    
    if advanced_visualization:
        st.subheader("advanced visualization")
        EDA.advanced_visualizations(df)

    
    if auto_model_trainer:
        st.subheader("auto model trainer")
        model.auto_model(df)
    



# else:
#     st.info("👆 Upload a CSV file to begin.")
