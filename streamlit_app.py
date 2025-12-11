import streamlit as st
import pandas as pd
import joblib
import json
st.set_page_config(page_title="Churn Predictor (Top 5 features)", layout="wide")
st.title("Netflix churn predictor — Top 5 features (batch predict)")

model = joblib.load("rf_top5_pipeline.pkl")
with open("top5_features.json","r") as f:
    top5 = json.load(f)

st.markdown("Upload a CSV of existing customers (same raw columns as training). The app will predict churn probability and class.")

uploaded_file = st.file_uploader("Upload CSV file with customer rows", type=["csv"])
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write("Preview of uploaded data (first 5 rows):")
    st.dataframe(df.head())

    try:
        probs = model.predict_proba(df)[:,1]
        preds = model.predict(df)
    except Exception as e:
        st.error("Error while predicting. Make sure your uploaded CSV has the same columns as the training data.\\n\\n" + str(e))
        st.stop()

    df_results = df.copy()
    df_results["churn_proba"] = probs
    df_results["churn_pred"] = preds

    st.markdown("## Predictions (first 20 rows)")
    st.dataframe(df_results.head(20))

    st.markdown("## Top 5 features used by the model (transformed feature names)")
    st.write(top5)

    st.markdown("### Download predictions")
    result_csv = df_results.to_csv(index=False).encode('utf-8')
    st.download_button("Download CSV", data=result_csv, file_name="predictions_top5.csv", mime="text/csv")
else:
    st.info("Upload a CSV file to start. The CSV should contain the same raw columns used in training.")