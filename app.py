import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Taxi Demand Forecast", layout="wide")

# ---------- Load resources ----------
@st.cache_resource
def load_model_bundle():
    return joblib.load("model_bundle_demo.pkl")

@st.cache_data
def load_df_app():
    df = pd.read_parquet("df_app.parquet")
    df["hour_ts"] = pd.to_datetime(df["hour_ts"])
    return df

bundle = load_model_bundle()
model = bundle["model"]
X_columns = bundle["feature_columns"]

df_app = load_df_app()

st.title("🚕 Taxi Demand Forecast (Demo App)")
st.caption("Short-term hourly demand forecasting by pickup zone (pu_location_id).")

# ---------- Helper: build features ----------
def build_features(ts: pd.Timestamp, hist: pd.Series, row_t0: pd.Series) -> pd.DataFrame:
    hour = ts.hour
    weekday = ts.weekday()  # 0..6
    is_weekend = weekday >= 5
    month = ts.month

    lag_1h = hist.iloc[-1] if len(hist) >= 1 else np.nan
    lag_24h = hist.iloc[-24] if len(hist) >= 24 else np.nan
    lag_168h = hist.iloc[-168] if len(hist) >= 168 else np.nan

    roll_24h = hist.tail(24).mean() if len(hist) >= 24 else np.nan
    roll_168h = hist.tail(168).mean() if len(hist) >= 168 else np.nan

    X = {
        "hour": hour,
        "weekday": weekday,
        "is_weekend": is_weekend,
        "month": month,
        "trips_lag_1h": lag_1h,
        "trips_lag_24h": lag_24h,
        "trips_lag_168h": lag_168h,
        "trips_roll_mean_24h": roll_24h,
        "trips_roll_mean_168h": roll_168h,
    }

    # borough one-hot (copié depuis la ligne réelle à t0)
    for c in X_columns:
        if c.startswith("borough_"):
            X[c] = bool(row_t0.get(c, False))

    X_df = pd.DataFrame([X])

    # compléter les colonnes manquantes
    for c in X_columns:
        if c not in X_df.columns:
            X_df[c] = 0

    return X_df[X_columns]

# ---------- Walk-forward simulation ----------
def simulate_zone_forecast_walkforward(
    df_zone: pd.DataFrame,
    start_ts: pd.Timestamp,
    horizon: int
):
    df_zone = df_zone.sort_values("hour_ts").copy()

    # vérifier start_ts
    if start_ts not in set(df_zone["hour_ts"]):
        raise ValueError("start_ts not found for this zone. Please pick an existing timestamp.")

    df_zone = df_zone.set_index("hour_ts")

    y_true_t0 = float(df_zone.loc[start_ts, "trips"])
    row_t0 = df_zone.loc[start_ts]

    hist = df_zone.loc[:start_ts, "trips"].tail(168).copy()
    preds = []

    for step in range(1, horizon + 1):
        ts_next = start_ts + pd.Timedelta(hours=step)
        X_next = build_features(ts_next, hist, row_t0)
        y_hat = float(model.predict(X_next)[0])
        y_hat = max(0.0, y_hat)

        preds.append({
            "forecast_for": ts_next,
            "pred_trips": y_hat,
            "used_lag_1h": float(X_next["trips_lag_1h"].iloc[0]),
            "used_lag_24h": None if pd.isna(X_next["trips_lag_24h"].iloc[0]) else float(X_next["trips_lag_24h"].iloc[0]),
            "used_roll_24h": None if pd.isna(X_next["trips_roll_mean_24h"].iloc[0]) else float(X_next["trips_roll_mean_24h"].iloc[0]),
        })

        # update history with prediction
        hist = pd.concat([hist, pd.Series([y_hat])], ignore_index=True).tail(168)

    return y_true_t0, pd.DataFrame(preds)

# ---------- UI ----------
left, right = st.columns([1, 2], gap="large")

with left:
    st.subheader("Inputs")

    pu_list = sorted(df_app["pu_location_id"].unique().tolist())
    pu = st.selectbox("Pickup Zone (pu_location_id)", pu_list, index=0)

    horizon = st.slider("Forecast horizon (hours)", 1, 24, 24)

    # timestamps disponibles pour cette zone (on évite une liste énorme)
    df_zone = df_app[df_app["pu_location_id"] == pu].sort_values("hour_ts")
    ts_options = df_zone["hour_ts"].tail(500).tolist()  # les 500 derniers
    ts = st.selectbox("Start timestamp (existing)", ts_options, index=len(ts_options)-1)

    run = st.button("Predict")

with right:
    st.subheader("Forecast output")

    if run:
        try:
            y_true_t0, forecast_df = simulate_zone_forecast_walkforward(
                df_zone.reset_index(drop=False),
                pd.Timestamp(ts),
                horizon
            )

            st.success(f"Start point (t0) true trips: {y_true_t0:.0f}")

            # Plot
            plot_df = forecast_df[["forecast_for", "pred_trips"]].copy()
            plot_df = plot_df.set_index("forecast_for")
            st.line_chart(plot_df)

            # Table
            st.dataframe(forecast_df, use_container_width=True)

        except Exception as e:
            st.error(str(e))
    else:
        st.info("Select a zone + timestamp, then click **Predict**.")
