import joblib
import numpy as np
import yfinance as yf
from keras.models import load_model

# load ML model + scaler
def load_stock_model(ticker):
    model = load_model(f"stock_app/ml/{ticker.lower()}_model.h5")
    scaler = joblib.load(f"stock_app/ml/{ticker.lower()}_scaler.pkl")
    target_scaler = joblib.load(f"stock_app/ml/{ticker.lower()}_target_scaler.pkl")
    return model, scaler, target_scaler

def predict_stock(ticker, window_size=60):

    feature_cols = ["Open", "High", "Low", "Close", "Volume", "Return", "MA_10", "MA_20", "Volatility", "RSI"]
    # load model & scalers (assumes load_stock_model defined)
    try:
        model, scaler, target_scaler = load_stock_model(ticker)
    except FileNotFoundError:
        return f"Model/scaler not found for {ticker}. Train it first."
    except Exception as e:
        return f"Error loading model/scaler: {e}"

    # fetch recent data
    df = yf.download(ticker, period="6mo", interval="1d")
    if df is None or df.shape[0] == 0:
        return f"No recent data for {ticker}."

    # features same as training
    df["Return"] = df["Close"].pct_change()
    df["MA_10"] = df["Close"].rolling(window=10).mean()
    df["MA_20"] = df["Close"].rolling(window=20).mean()
    df["Volatility"] = df["Close"].pct_change().rolling(window=10).std()
    df["RSI"] = 100 - (100 / (1 + (df["Return"].rolling(14).mean() / df["Return"].rolling(14).std())))
    df = df.dropna()

    # check enough rows
    if len(df) < window_size:
        return f"Not enough data to predict (need {window_size} rows, got {len(df)})."

    # prepare features (ensure feature_cols exists in scope)
    features = df[feature_cols].values  # feature_cols defined in your training pipeline
    try:
        scaled_features = scaler.transform(features)
    except Exception as e:
        return f"Scaler transform error: {e}. Check feature order and scaler."

    # model input
    X_test = np.array([scaled_features[-window_size:]])  # shape (1, window_size, n_features)

    # prediction (model.predict returns array)
    predicted_return_scaled = model.predict(X_test)  # e.g. shape (1,1) or (1,)
    predicted_return_scaled = np.asarray(predicted_return_scaled).reshape(-1, 1)  # ensure 2D for inverse_transform

    # inverse transform safely
    try:
        predicted_return = target_scaler.inverse_transform(predicted_return_scaled)[0, 0]
    except Exception:
        # fallback: squeeze and convert to float
        predicted_return = float(np.squeeze(predicted_return_scaled))

    # ensure scalar float
    predicted_return = float(np.squeeze(predicted_return))

    # sanity checks
    if np.isnan(predicted_return) or np.isinf(predicted_return):
        return f"Model returned non-finite predicted return: {predicted_return}"

    current_price = float(df["Close"].values[-1])
    predicted_price = current_price * (1 + predicted_return)

    # decision thresholds
    if predicted_return > 0.003:   # +0.3%
      decision = "BUY ✅"
    elif predicted_return < -0.003: # -0.3%
      decision = "SELL ❌"
    else:
      decision = "HOLD ⚖️"

    # return f"{ticker}: Current {current_price:.2f}, Predicted {predicted_price:.2f} (Return {predicted_return*100:.2f}%) → {decision}"

    return {
        "ticker": ticker,
        "current_price": round(current_price, 2),
        "predicted_price": round(predicted_price, 2),
        "predicted_return": round(predicted_return * 100, 2),
        "signal": decision,
    }

