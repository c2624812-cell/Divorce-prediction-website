
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import joblib
from pathlib import Path

st.set_page_config(page_title="Divorce Prediction Model", page_icon="📊", layout="centered")

st.title("Divorce Prediction Model")
st.caption("Educational machine-learning demonstration")

st.warning(
    "Disclaimer: This is an educational machine-learning demonstration, "
    "not a real-world relationship assessment. Its output must not be used "
    "to make personal, legal, or relationship decisions."
)

MODEL_FILE = Path("divorce_prediction_model.pkl")
REFERENCE_FILE = Path("reference.csv")

if not MODEL_FILE.exists() or not REFERENCE_FILE.exists():
    st.error("Required model or reference file is missing from the app folder.")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)

@st.cache_data
def load_reference():
    return pd.read_csv(REFERENCE_FILE)

try:
    model = load_model()
    reference = load_reference()
except Exception as exc:
    st.error(f"Could not load model/reference file: {exc}")
    st.stop()

feature_names = list(getattr(model, "feature_names_in_", []))
if len(feature_names) != 54:
    st.error(f"Expected 54 model features, but found {len(feature_names)}.")
    st.stop()

required = {"atribute_id", "description"}
if not required.issubset(reference.columns):
    st.error("reference.csv must contain atribute_id and description columns.")
    st.stop()

description_map = dict(
    zip(reference["atribute_id"].astype(str), reference["description"].astype(str))
)

st.markdown("### Answer all 54 questions")
st.write("Choose a response from 0 to 4 for each question, using the scale provided by your project/course.")

answers = {}
for section_index, start in enumerate(range(0, 54, 18), start=1):
    end = min(start + 18, 54)
    with st.expander(f"Section {section_index} — Questions {start + 1} to {end}", expanded=(section_index == 1)):
        for feature in feature_names[start:end]:
            qid = str(feature).removeprefix("Q")
            question = description_map.get(qid, f"Question {qid}")
            answers[feature] = st.select_slider(
                f"{feature}. {question}",
                options=[0, 1, 2, 3, 4],
                value=0,
                key=f"answer_{feature}"
            )

if st.button("🔎 PREDICT", type="primary", use_container_width=True):
    try:
        input_df = pd.DataFrame([[answers[name] for name in feature_names]], columns=feature_names)
        predicted_class = model.predict(input_df)[0]
        st.subheader("Prediction result")
        st.write(f"Predicted class: **{predicted_class}**")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_df)[0]
            classes = list(model.classes_)
            for cls, probability in zip(classes, probabilities):
                st.write(f"Class {cls}: {probability * 100:.1f}%")

        st.info(
            "This result is only the output of the trained model for the selected answers. "
            "It is not a reliable assessment of a marriage or a prediction of whether "
            "any real couple will divorce."
        )
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")