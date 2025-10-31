import pandas as pd
import os

def save_uploaded_file(uploaded_file):
    """Save uploaded CSV file to 'uploads' folder and return path."""
    os.makedirs("uploads", exist_ok=True)
    file_path = os.path.join("uploads", uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return file_path


def load_csv(file_path):
    """Load CSV into pandas DataFrame."""
    try:
        df = pd.read_csv(file_path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(file_path, encoding="latin1")
    return df
