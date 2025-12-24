import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet
from sklearn.metrics import mean_absolute_error

st.set_page_config(page_title="Retail Sales Forecasting", layout="wide")

def main():
    st.title("🛍️ Retail Sales Forecasting System")
    st.write("Upload Retail Sales CSV (Kaggle TEVEC dataset supported)")

    uploaded_file = st.file_uploader("📁 Upload Retail Sales CSV", type="csv")

    if uploaded_file is not None:
        # -------------------------------
        # LOAD DATA
        # -------------------------------
        df = pd.read_csv(uploaded_file)

        st.subheader("🔍 Raw Dataset Preview")
        st.dataframe(df.head())

        # -------------------------------
        # CLEAN DATA (IMPORTANT FIX)
        # -------------------------------

        # Remove git merge conflict rows like <<<<<<< HEAD
        first_col = df.columns[0]
        df = df[~df[first_col].astype(str).str.contains("<<<<|====|>>>>", regex=True)]

        # Standardize column names
        df.columns = [c.strip() for c in df.columns]

        # Try common column names
        if 'Date' not in df.columns:
            if 'date' in df.columns:
                df.rename(columns={'date': 'Date'}, inplace=True)
            else:
                st.error("❌ Date column not found in dataset")
                return

        if 'Sales' not in df.columns:
            if 'Weekly_Sales' in df.columns:
                df.rename(columns={'Weekly_Sales': 'Sales'}, inplace=True)
            elif 'sales' in df.columns:
                df.rename(columns={'sales': 'Sales'}, inplace=True)
            else:
                st.error("❌ Sales column not found in dataset")
                return

        # Convert Date safely
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

        # Drop invalid dates
        df = df.dropna(subset=['Date'])

        # Keep only required columns
        df = df[['Date', 'Sales']]

        # Sort by date
        df = df.sort_values('Date')

        # -------------------------------
        # SHOW CLEAN DATA
        # -------------------------------
        st.subheader("✅ Cleaned Dataset")
        st.dataframe(df.head())

        # -------------------------------
        # HISTORICAL SALES PLOT
        # -------------------------------
        st.subheader("📈 Historical Sales Trend")
        st.line_chart(df.set_index("Date")["Sales"])

        # -------------------------------
        # PREPARE FOR PROPHET
        # -------------------------------
        prophet_df = df.rename(columns={'Date': 'ds', 'Sales': 'y'})

        # Train-test split
        if len(prophet_df) < 60:
            st.error("❌ Dataset too small for forecasting")
            return

        train = prophet_df[:-30]
        test = prophet_df[-30:]

        # -------------------------------
        # MODEL TRAINING
        # -------------------------------
        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False
        )

        model.fit(train)

        # -------------------------------
        # FORECAST
        # -------------------------------
        future = model.make_future_dataframe(periods=30)
        forecast = model.predict(future)

        # -------------------------------
        # FORECAST PLOT
        # -------------------------------
        st.subheader("📊 Sales Forecast")
        fig1 = model.plot(forecast)
        st.pyplot(fig1)

        # -------------------------------
        # FORECAST VS ACTUAL
        # -------------------------------
        st.subheader("📉 Forecast vs Actual")
        forecast_test = forecast.tail(30)

        fig2, ax = plt.subplots()
        ax.plot(test['ds'], test['y'], label="Actual Sales")
        ax.plot(forecast_test['ds'], forecast_test['yhat'], label="Predicted Sales")
        ax.set_xlabel("Date")
        ax.set_ylabel("Sales")
        ax.legend()
        st.pyplot(fig2)

        # -------------------------------
        # EVALUATION
        # -------------------------------
        mae = mean_absolute_error(test['y'], forecast_test['yhat'])
        st.success(f"✅ Mean Absolute Error (MAE): {mae:.2f}")

    else:
        st.info("👆 Please upload a CSV file to start forecasting")

if __name__ == "__main__":
    main()
