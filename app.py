import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.title("IPL Match Winner Predictor (Super Dataset)")

# Load dataset
df = pd.read_csv("ipl_super_dataset.csv")

st.write("### Loaded Dataset Columns:")
st.write(list(df.columns))

# DROP NON-ML COLUMNS IF PRESENT
drop_cols = ["id", "match_id", "date", "season"]
for col in drop_cols:
    if col in df.columns:
        df = df.drop(col, axis=1)

# ENSURE 'winner' exists
if "winner" not in df.columns:
    st.error("Dataset must contain a 'winner' column!")
    st.stop()

# FIND STRING COLUMNS AUTOMATICALLY
label_cols = df.select_dtypes(include=['object']).columns

# Dictionary to store encoders for each column
encoders = {}

# Encode all string columns
for col in label_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# X-Y SPLIT
X = df.drop("winner", axis=1)
y = df["winner"]

# TRAIN-TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# MODEL
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=20,
    random_state=42
)
model.fit(X_train, y_train)

# ACCURACY
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
st.write(f"### Model Accuracy: {accuracy * 100:.2f}%")

# -----------------------------
# UI FOR PREDICTION
# -----------------------------
st.header("Predict Match Winner")

input_data = {}

for col in X.columns:
    if col in encoders:  # only use encoder for categorical columns
        le = encoders[col]
        original_vals = le.classes_
        choice = st.selectbox(col, original_vals)
        encoded_choice = le.transform([choice])[0]
    else:  # numeric column
        min_val = int(df[col].min())
        max_val = int(df[col].max())
        choice = st.number_input(col, min_value=min_val, max_value=max_val, value=min_val)
        encoded_choice = choice

    input_data[col] = [encoded_choice]

input_df = pd.DataFrame(input_data)

if st.button("Predict Winner"):
    pred = model.predict(input_df)[0]
    winner = encoders["winner"].inverse_transform([pred])[0]
    st.success(f"### 🏆 Predicted Winner: **{winner}**")