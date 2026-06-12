# Tesla Stock Price Prediction using Deep Learning

## Project Overview

This project predicts Tesla stock closing prices using Deep Learning models:

* SimpleRNN
* LSTM

The project includes data preprocessing, visualization, model training, evaluation, hyperparameter tuning, future forecasting, and Streamlit deployment.

## Dataset

Tesla Historical Stock Price Dataset (TSLA.csv)

Features:

* Date
* Open
* High
* Low
* Close
* Adj Close
* Volume

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-Learn
* TensorFlow/Keras
* Streamlit

## Model Performance

### SimpleRNN

* MSE: 453.72
* RMSE: 21.30
* MAE: 15.55

### LSTM

* MSE: 605.98
* RMSE: 24.62
* MAE: 19.40

## Forecast Results

* 1 Day Forecast: 586.76
* 5 Day Forecast: 633.71
* 10 Day Forecast: 548.07

## Streamlit Application

Run locally:

streamlit run app.py

## Author

Anusha Singh
