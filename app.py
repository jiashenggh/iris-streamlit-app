import streamlit as st
from src.inference import get_prediction

# Initialise session state
if "input_features" not in st.session_state:
    st.session_state["input_features"] = {}


def app_sidebar():

    st.sidebar.header("🌸 Iris Flower Features")

    sepal_length = st.sidebar.number_input(
        "Sepal Length (cm)",
        min_value=4.0,
        max_value=8.0,
        value=5.1,
        step=0.1
    )

    sepal_width = st.sidebar.number_input(
        "Sepal Width (cm)",
        min_value=2.0,
        max_value=5.0,
        value=3.5,
        step=0.1
    )

    petal_length = st.sidebar.number_input(
        "Petal Length (cm)",
        min_value=1.0,
        max_value=7.0,
        value=1.4,
        step=0.1
    )

    petal_width = st.sidebar.number_input(
        "Petal Width (cm)",
        min_value=0.1,
        max_value=3.0,
        value=0.2,
        step=0.1
    )

    col1, col2 = st.sidebar.columns(2)

    with col1:
        predict_button = st.button("Predict")

    with col2:
        reset_button = st.button("Reset")

    if predict_button:
        st.session_state["input_features"] = {
            "sepal_length": sepal_length,
            "sepal_width": sepal_width,
            "petal_length": petal_length,
            "petal_width": petal_width
        }

    if reset_button:
        st.session_state["input_features"] = {}


def app_body():

    st.title("🌸 Iris Flower Classification")

    st.write(
        """
        This application predicts whether an Iris flower is **Setosa** or **Other**
        using a trained Machine Learning model.
        """
    )

    if st.session_state["input_features"]:

        prediction = get_prediction(
            sepal_length=st.session_state["input_features"]["sepal_length"],
            sepal_width=st.session_state["input_features"]["sepal_width"],
            petal_length=st.session_state["input_features"]["petal_length"],
            petal_width=st.session_state["input_features"]["petal_width"]
        )

        st.subheader("Prediction Result")

        if prediction == 1:
            st.success("🌼 Predicted Class: Setosa")
        else:
            st.info("🌺 Predicted Class: Other")


def main():

    app_sidebar()
    app_body()


if __name__ == "__main__":
    main()