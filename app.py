from pathlib import Path
import pickle

import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).with_name("group_estimate_model.pickle")


@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        st.error("The model file is missing. Run `python train_model.py` first.")
        st.stop()

    with MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)


st.set_page_config(page_title="GroupEstimate Demo")
st.title("Week 9: GroupEstimate Demo")
st.write(
    "Estimate an illustrative review score from a country and roast profile. "
    "The bundled model uses synthetic example data, not real coffee reviews."
)

model = load_model()
group_keys = list(model.group_estimates)
feature_options = {
    feature: sorted({group[index] for group in group_keys})
    for index, feature in enumerate(model.feature_names)
}

selected = {}
columns = st.columns(len(model.feature_names))
for column, feature in zip(columns, model.feature_names):
    selected[feature] = column.selectbox(
        feature.replace("_", " ").title(),
        feature_options[feature],
    )

if st.button("Estimate score", type="primary"):
    observation = pd.DataFrame([selected], columns=model.feature_names)
    prediction = model.predict(observation)[0]
    if pd.isna(prediction):
        st.warning("There is no estimate for this combination in the demo model.")
    else:
        st.metric("Illustrative estimated score", f"{prediction:.1f} / 100")
