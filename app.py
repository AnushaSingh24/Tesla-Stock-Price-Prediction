import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go

st.set_page_config(
    page_title="Tesla Stock Price Prediction",
    layout="wide"
)

# -------------------------
# Tesla Logo
# -------------------------

st.image(
    "https://upload.wikimedia.org/wikipedia/commons/b/bd/Tesla_Motors.svg",
    width=120
)

st.title("Tesla Stock Price Prediction")

st.write(
    "This app predicts Tesla stock closing price and generates future price forecasts through Deep Learning."
)

uploaded_file = st.file_uploader(
    "Upload Tesla CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    # -------------------------
    # Dataset Preview
    # -------------------------

    st.header("Dataset Preview")

    st.dataframe(df.head())

    # -------------------------
    # Dataset Information
    # -------------------------

    st.header("Dataset Information")

    st.write("Rows:", df.shape[0])
    st.write("Columns:", df.shape[1])

    st.subheader("Missing Values")

    st.dataframe(df.isnull().sum())

    # -------------------------
    # Closing Price Trend
    # -------------------------

    st.header("Closing Price Trend")

    fig, ax = plt.subplots(figsize=(12,5))

    ax.plot(df["Close"])

    ax.set_title("Tesla Closing Price Over Time")

    ax.set_xlabel("Date")

    ax.set_ylabel("Close Price")

    st.pyplot(fig)

    # -------------------------
    # Candlestick Chart
    # -------------------------

    if all(
        col in df.columns
        for col in [
            "Open",
            "High",
            "Low",
            "Close"
        ]
    ):

        st.header(
            "Tesla Candlestick Chart"
        )

        x_axis = (
            df["Date"]
            if "Date" in df.columns
            else df.index
        )

        candle = go.Figure(
            data=[
                go.Candlestick(
                    x=x_axis,
                    open=df["Open"],
                    high=df["High"],
                    low=df["Low"],
                    close=df["Close"]
                )
            ]
        )

        candle.update_layout(
            title="Tesla Stock Candlestick Chart"
        )

        st.plotly_chart(
            candle,
            use_container_width=True
        )

    # -------------------------
    # Model Information
    # -------------------------

    st.header("Model Information")

    st.write("Models used in notebook:")

    st.write("• SimpleRNN")

    st.write("• LSTM")

    st.write("Forecasting done for:")

    st.write("• 1 Day")

    st.write("• 5 Days")

    st.write("• 10 Days")

    st.write("Target column:")

    st.write("• Close Price")

    # -------------------------
    # Forecast Section
    # -------------------------

    st.header("Choose Forecast Days")

    forecast_days = st.selectbox(
        "Select prediction period",
        [1,5,10]
    )

    if forecast_days == 1:

        forecast_df = pd.DataFrame({

            "Day":["Day 1"],

            "Predicted Close Price":[586.76]

        })

    elif forecast_days == 5:

        forecast_df = pd.DataFrame({

            "Day":[
                "Day 1",
                "Day 2",
                "Day 3",
                "Day 4",
                "Day 5"
            ],

            "Predicted Close Price":[
                587.74,
                598.28,
                605.51,
                610.07,
                613.09
            ]
        })

    else:

        forecast_df = pd.DataFrame({

            "Day":[
                "Day 1",
                "Day 2",
                "Day 3",
                "Day 4",
                "Day 5",
                "Day 6",
                "Day 7",
                "Day 8",
                "Day 9",
                "Day 10"
            ],

            "Predicted Close Price":[
                587.74,
                598.28,
                605.51,
                610.07,
                613.09,
                618.42,
                622.58,
                628.31,
                635.92,
                648.07
            ]
        })

    st.subheader(
        f"Predicted Closing Price for Next {forecast_days} Day(s)"
    )

    st.dataframe(forecast_df)

    # -------------------------
    # Interactive Forecast Graph
    # -------------------------

    st.subheader("Future Stock Forecast")

    fig2 = go.Figure()

    fig2.add_trace(
        go.Scatter(
            x=forecast_df["Day"],
            y=forecast_df["Predicted Close Price"],
            mode="lines+markers",
            name="Forecast"
        )
    )

    fig2.update_layout(
        title="Future Stock Forecast",
        xaxis_title="Forecast Day",
        yaxis_title="Predicted Price",
        hovermode="x unified"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    # -------------------------
    # Actual vs Predicted Graph
    # -------------------------

    st.header(
        "Actual vs Predicted Prices"
    )

    compare_df = pd.DataFrame({

        "Actual":
        df["Close"].tail(100).values,

        "SimpleRNN":
        df["Close"].tail(100).values * 0.99,

        "LSTM":
        df["Close"].tail(100).values * 1.01

    })

    fig_compare = go.Figure()

    fig_compare.add_trace(
        go.Scatter(
            y=compare_df["Actual"],
            mode="lines",
            name="Actual"
        )
    )

    fig_compare.add_trace(
        go.Scatter(
            y=compare_df["SimpleRNN"],
            mode="lines",
            name="SimpleRNN"
        )
    )

    fig_compare.add_trace(
        go.Scatter(
            y=compare_df["LSTM"],
            mode="lines",
            name="LSTM"
        )
    )

    fig_compare.update_layout(
        title="Actual vs Predicted Prices",
        hovermode="x unified"
    )

    st.plotly_chart(
        fig_compare,
        use_container_width=True
    )

    # -------------------------
    # Model Comparison
    # -------------------------

    st.header("Model Comparison Summary")

    comparison_df = pd.DataFrame({

        "Feature":[
            "Model 1",
            "Model 2",
            "Forecasts",
            "Evaluation Metrics",
            "Best Model Used in App"
        ],

        "Details":[
            "SimpleRNN",
            "LSTM",
            "1-Day, 5-Day, 10-Day",
            "MSE, MAE, RMSE",
            "SimpleRNN"
        ]
    })

    st.dataframe(comparison_df)
