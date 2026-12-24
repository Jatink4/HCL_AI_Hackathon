"""Demand forecasting and inventory projection."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


GROUPS = ["Product_ID", "Warehouse_ID"]
CATEGORICAL_FEATURES = ["Product_ID", "Warehouse_ID", "Weekday"]
NUMERIC_FEATURES = ["Promotion_Flag", "Lag_1", "Lag_7", "Lag_14", "Average_7"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def _prepare_records(records):
    required = {"Date", "Product_ID", "Warehouse_ID", "Demand"}
    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"Demand data is missing columns: {', '.join(sorted(missing))}")

    frame = records.copy()
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    if frame[["Date", *GROUPS]].isna().any().any():
        raise ValueError("Date, Product_ID, and Warehouse_ID cannot be blank.")
    if frame.duplicated(["Date", *GROUPS]).any():
        raise ValueError("Demand data has duplicate date/product/warehouse rows.")

    frame["Demand"] = pd.to_numeric(frame["Demand"], errors="coerce")
    if "Promotion_Flag" not in frame:
        frame["Promotion_Flag"] = 0
    frame["Promotion_Flag"] = pd.to_numeric(
        frame["Promotion_Flag"], errors="coerce"
    ).fillna(0)
    return frame.sort_values(["Date", *GROUPS]).reset_index(drop=True)


def _add_features(records):
    frame = records.sort_values(["Date", *GROUPS]).copy()
    frame["Weekday"] = frame["Date"].dt.dayofweek.astype("string")
    past_demand = frame.groupby(GROUPS)["Demand"]
    for days in (1, 7, 14):
        frame[f"Lag_{days}"] = past_demand.shift(days)
    frame["Average_7"] = past_demand.transform(
        lambda values: values.shift(1).rolling(7, min_periods=1).mean()
    )
    return frame


def _make_model():
    preparation = ColumnTransformer([
        ("category", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ("number", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
    ])
    forest = RandomForestRegressor(
        n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=-1
    )
    return make_pipeline(preparation, forest)


def _fit_model(records):
    training = _add_features(records).dropna(subset=["Demand"])
    if training.empty:
        raise ValueError("There are no known demand values available for training.")
    model = _make_model()
    model.fit(training[FEATURES], training["Demand"])
    return model


def evaluate_model(records, holdout_days=14):
    """Compare rolling one-day predictions with a weighted-average baseline."""
    frame = _prepare_records(records)
    if holdout_days < 1:
        raise ValueError("holdout_days must be at least one.")
    cutoff = frame["Date"].max() - pd.Timedelta(days=holdout_days - 1)
    training = frame[frame["Date"] < cutoff]
    if training["Demand"].notna().sum() == 0:
        raise ValueError("Not enough history before the validation period.")

    model = _fit_model(training)
    test = _add_features(frame)
    test = test[test["Date"] >= cutoff].copy()
    test["Model_Forecast"] = model.predict(test[FEATURES])

    baselines = {}
    for key, group in training.groupby(GROUPS):
        values = group.sort_values("Date")["Demand"].dropna().tail(28).to_numpy()
        if len(values):
            baselines[key] = float(
                np.average(values, weights=np.arange(1, len(values) + 1))
            )

    test["Baseline_Forecast"] = [
        baselines.get((product, warehouse), np.nan)
        for product, warehouse in zip(test["Product_ID"], test["Warehouse_ID"])
    ]
    valid = test["Demand"].notna() & test["Baseline_Forecast"].notna()
    if not valid.any():
        raise ValueError("No known demand values are available for validation.")

    return {
        "model_mae": float(
            np.abs(test.loc[valid, "Demand"] - test.loc[valid, "Model_Forecast"]).mean()
        ),
        "baseline_mae": float(
            np.abs(test.loc[valid, "Demand"] - test.loc[valid, "Baseline_Forecast"]).mean()
        ),
        "tested_rows": int(valid.sum()),
    }


def forecast_demand(records, days=7):
    """Forecast each product/warehouse pair recursively for the requested days."""
    if days < 1:
        raise ValueError("days must be at least one.")
    frame = _prepare_records(records)
    model = _fit_model(frame)
    history = frame[["Date", *GROUPS, "Demand", "Promotion_Flag"]].copy()
    pairs = frame[GROUPS].drop_duplicates().sort_values(GROUPS)
    latest = frame["Date"].max()
    results = []

    for offset in range(1, days + 1):
        forecast_date = latest + pd.Timedelta(days=offset)
        future = pairs.copy()
        future["Date"] = forecast_date
        future["Demand"] = np.nan
        future["Promotion_Flag"] = 0

        combined = pd.concat([history, future[history.columns]], ignore_index=True)
        features = _add_features(combined)
        features = features[features["Date"] == forecast_date].sort_values(GROUPS)
        future = future.sort_values(GROUPS).reset_index(drop=True)
        future["Forecast_Demand"] = np.maximum(
            model.predict(features[FEATURES]), 0
        )
        future["Demand"] = future["Forecast_Demand"]
        history = pd.concat(
            [history, future[history.columns]], ignore_index=True
        )
        results.append(future[["Date", *GROUPS, "Forecast_Demand"]])

    return pd.concat(results, ignore_index=True)


def _open_receipts(deliveries, cutoff):
    required = {
        "Product_ID", "Warehouse_ID", "Promised_Date", "Ordered_Units",
        "Delivered_Units", "Delivery_Status",
    }
    missing = required - set(deliveries.columns)
    if missing:
        raise ValueError(f"Delivery data is missing columns: {', '.join(sorted(missing))}")

    frame = deliveries.copy()
    frame["Promised_Date"] = pd.to_datetime(frame["Promised_Date"], errors="coerce")
    frame["Ordered_Units"] = pd.to_numeric(frame["Ordered_Units"], errors="coerce")
    frame["Delivered_Units"] = pd.to_numeric(frame["Delivered_Units"], errors="coerce")
    status = frame["Delivery_Status"].astype("string").str.strip().str.lower()
    future_open = frame[
        status.eq("open")
        & frame["Promised_Date"].gt(cutoff)
        & frame["Ordered_Units"].notna()
    ]

    receipts = {}
    for row in future_open.itertuples(index=False):
        estimated = pd.isna(row.Delivered_Units)
        quantity = (
            row.Ordered_Units
            if estimated
            else max(0, row.Ordered_Units - row.Delivered_Units)
        )
        key = (row.Product_ID, row.Warehouse_ID, row.Promised_Date)
        previous_quantity, previous_estimated = receipts.get(key, (0, False))
        receipts[key] = (previous_quantity + quantity, previous_estimated or estimated)
    return receipts


def project_stock(records, deliveries, forecast):
    """Project stock by day; open POs with blank delivered units are estimates."""
    frame = _prepare_records(records)
    if "Closing_Stock" not in frame:
        raise ValueError("Inventory data is missing Closing_Stock.")
    forecast = forecast.copy()
    forecast["Date"] = pd.to_datetime(forecast["Date"], errors="coerce")
    latest = frame["Date"].max()
    receipts = _open_receipts(deliveries, latest)
    starting_rows = frame.sort_values("Date").groupby(GROUPS, as_index=False).tail(1)
    starting_stock = {
        (row.Product_ID, row.Warehouse_ID): row.Closing_Stock
        for row in starting_rows.itertuples()
    }

    output = []
    for key, group in forecast.groupby(GROUPS):
        current_stock = starting_stock.get(key, np.nan)
        demand_values = group["Forecast_Demand"].dropna()
        average_demand = demand_values.mean() if len(demand_values) else np.nan
        days_to_cover = (
            current_stock / average_demand
            if pd.notna(current_stock) and average_demand > 0
            else np.nan
        )
        risk = (
            0 if days_to_cover >= 10
            else 1 if days_to_cover >= 7
            else 2 if pd.notna(days_to_cover)
            else pd.NA
        )

        daily = []
        for row in group.sort_values("Date").itertuples(index=False):
            quantity, estimated = receipts.get(
                (row.Product_ID, row.Warehouse_ID, row.Date), (0, False)
            )
            projected = (
                current_stock + quantity - row.Forecast_Demand
                if pd.notna(current_stock)
                else np.nan
            )
            daily.append({
                "Date": row.Date,
                "Product_ID": row.Product_ID,
                "Warehouse_ID": row.Warehouse_ID,
                "Forecast_Demand": row.Forecast_Demand,
                "Incoming_Units": quantity,
                "Receipt_Estimated": estimated,
                "Projected_Stock": projected,
            })
            current_stock = projected

        known_stock = [
            row["Projected_Stock"]
            for row in daily
            if pd.notna(row["Projected_Stock"])
        ]
        shortfall = max(0, -min(known_stock)) if known_stock else np.nan
        for row in daily:
            row["Days_to_Cover"] = days_to_cover
            row["Risk_Score"] = risk
            row["Shortfall_Units"] = shortfall
            output.append(row)

    return pd.DataFrame(output)


def suggest_actions(projection, notes):
    """Return possible actions with source references and explicit uncertainty."""
    current_notes = notes[
        notes["Status"].astype("string").str.lower().eq("current")
    ]
    transfer_note = current_notes[
        current_notes["Title"].astype("string").str.contains(
            "transfer guidance", case=False, na=False
        )
    ]
    actions = []
    transfer_source = (
        transfer_note.iloc[0]["Document_ID"] if not transfer_note.empty else None
    )
    summaries = list(projection.groupby(GROUPS))
    for key, target in summaries:
        shortfall = target["Shortfall_Units"].iloc[0]
        if pd.isna(shortfall) or shortfall <= 0 or transfer_source is None:
            continue
        shortage_rows = target[target["Projected_Stock"] < 0]
        deadline = shortage_rows["Date"].min() if not shortage_rows.empty else pd.NaT

        for donor_key, donor in summaries:
            if donor_key[0] != key[0] or donor_key[1] == key[1]:
                continue
            donor_stock = donor["Projected_Stock"].dropna()
            surplus = donor_stock.min() if len(donor_stock) else 0
            if surplus <= 0:
                continue
            arrival = projection["Date"].min() + pd.Timedelta(days=5)
            actions.append({
                "Product_ID": key[0],
                "Shortage_Warehouse": key[1],
                "Action": "Possible inter-warehouse transfer",
                "Source": donor_key[1],
                "Quantity": min(shortfall, surplus),
                "Arrives_By": arrival,
                "Before_Deadline": arrival <= deadline if pd.notna(deadline) else "Unknown",
                "Approval": "Required if expedited",
                "Extra_Cost": "Unknown",
                "Risks": "Verify origin safety stock and transfer route",
                "Status": "Candidate; verify origin safety stock and route",
                "Source_ID": transfer_source,
            })

    for key, target in summaries:
        shortfall = target["Shortfall_Units"].iloc[0]
        if pd.isna(shortfall) or shortfall <= 0:
            continue
        for note in current_notes.itertuples(index=False):
            scope = str(note.Product_or_Supplier).upper().replace(" ", "").split("/")
            suppliers = [value for value in scope if value.startswith("S")]
            if key[0] not in scope or not suppliers:
                continue
            text = str(note.Document_Text).lower()
            if "alternative" not in text and "offer" not in text:
                continue
            actions.append({
                "Product_ID": key[0],
                "Shortage_Warehouse": key[1],
                "Action": "Check alternative supplier",
                "Source": ", ".join(suppliers),
                "Quantity": "Unknown",
                "Arrives_By": "Unknown",
                "Before_Deadline": "Unknown",
                "Approval": "Human confirmation required",
                "Extra_Cost": "See source note; verify with procurement",
                "Risks": "Availability and lead time are unconfirmed",
                "Status": "Unconfirmed; do not treat as feasible",
                "Source_ID": note.Document_ID,
            })
    return actions