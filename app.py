import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Tesla Stock Price Prediction",
    layout="wide"
)

st.title(
    "Tesla Stock Price Prediction using Deep Learning"
)

uploaded_file = st.file_uploader(
    "Upload Tesla CSV Dataset",
    type=["csv"]
)

if uploaded_file:

    df = pd.read_csv(
        uploaded_file
    )

    st.subheader(
        "Dataset Preview"
    )

    st.dataframe(
        df.head()
    )

    st.subheader(
        "Closing Price Trend"
    )

    fig,ax = plt.subplots(
        figsize=(12,5)
    )

    ax.plot(
        df["Close"]
    )

    ax.set_title(
        "Tesla Closing Price"
    )

    st.pyplot(fig)

    st.subheader(
        "Model Comparison"
    )

    metrics = pd.DataFrame({

        "Model":[
            "SimpleRNN",
            "LSTM"
        ],

        "RMSE":[
            21.30,
            24.62
        ]
    })

    st.dataframe(metrics)

    st.subheader(
    "Future Forecast"
)

col1,col2,col3 = st.columns(3)

with col1:
    st.metric(
        "1 Day Forecast",
        "$586.76"
    )

with col2:
    st.metric(
        "5 Day Forecast",
        "$633.71"
    )

with col3:
    st.metric(
        "10 Day Forecast",
        "$548.07"
    )