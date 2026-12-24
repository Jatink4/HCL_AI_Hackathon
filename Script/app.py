
import sys
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Script.analysis import evaluate_model, forecast_demand, project_stock, suggest_actions
from clean import load_data
from Script.reasoning_tf_idf import search_notes


st.set_page_config(page_title="Supply Chain Planner", layout="wide")
st.title("Supply Chain Planner")


@st.cache_data(show_spinner=False)
def get_data():
    return load_data()


@st.cache_data(show_spinner="Training the model and preparing forecasts...")
def get_results(inventory, deliveries):
    evaluation = evaluate_model(inventory)
    forecast = forecast_demand(inventory)
    projection = project_stock(inventory, deliveries, forecast)
    return evaluation, projection


try:
    data = get_data()
    inventory = data["Demand_Inventory"]
    deliveries = data["Supplier_Deliveries"]
    notes = data["Operational_Documents"]
    evaluation, projection = get_results(inventory, deliveries)
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.stop()

cutoff = inventory["Date"].max()
st.caption(
    f"Forecast cutoff: {cutoff:%Y-%m-%d}. "
    "Forecasts start the next day; future promotions are assumed off."
)
st.caption(
    "Open purchase orders with blank delivered quantities are included as "
    "estimated full receipts. Confirm them before making commitments."
)

missing_rows = inventory["Demand"].isna().sum()
summary = projection.groupby(
    ["Product_ID", "Warehouse_ID"], as_index=False
).agg({
    "Risk_Score": "first",
    "Shortfall_Units": "first",
})
high_risk = int(summary["Risk_Score"].eq(2).sum())
shortage_count = int(summary["Shortfall_Units"].fillna(0).gt(0).sum())

metric_columns = st.columns(4)
metric_columns[0].metric("Product–warehouse pairs", len(summary))
metric_columns[1].metric("High-risk pairs", high_risk)
metric_columns[2].metric("Pairs with shortfall", shortage_count)
metric_columns[3].metric("Unknown demand rows", int(missing_rows))

st.subheader("Forecast model check")
st.write(
    f"Rolling holdout MAE — Random Forest: **{evaluation['model_mae']:.2f}**; "
    f"weighted-average baseline: **{evaluation['baseline_mae']:.2f}** "
    f"({evaluation['tested_rows']} known test rows)."
)
if evaluation["model_mae"] >= evaluation["baseline_mae"]:
    st.warning(
        "The model did not beat the baseline on this holdout. "
        "Treat its forecast as experimental and review the model before relying on it."
    )

st.subheader("Seven-day inventory outlook")
products = ["All"] + sorted(projection["Product_ID"].unique().tolist())
warehouses = ["All"] + sorted(projection["Warehouse_ID"].unique().tolist())
filter_columns = st.columns(2)
selected_product = filter_columns[0].selectbox("Product", products)
selected_warehouse = filter_columns[1].selectbox("Warehouse", warehouses)

visible = projection.copy()
if selected_product != "All":
    visible = visible[visible["Product_ID"] == selected_product]
if selected_warehouse != "All":
    visible = visible[visible["Warehouse_ID"] == selected_warehouse]
st.dataframe(visible, width="stretch", hide_index=True)

if selected_product != "All" and selected_warehouse != "All":
    chart = visible.set_index("Date")[["Projected_Stock"]]
    st.line_chart(chart)

st.subheader("Possible actions")
actions = suggest_actions(projection, notes)
if actions:
    action_frame = pd.DataFrame(actions)
    if selected_product != "All":
        action_frame = action_frame[action_frame["Product_ID"] == selected_product]
    if selected_warehouse != "All":
        action_frame = action_frame[
            action_frame["Shortage_Warehouse"] == selected_warehouse
        ]
    st.dataframe(action_frame, width="stretch", hide_index=True)
    st.caption(
        "Candidates are not commitments. Verify inventory, lead time, cost, "
        "approval, and supplier availability."
    )
else:
    st.info("No supported action was found for the current forecast.")

st.subheader("Search operational notes")
question = st.text_input("Ask about a policy, supplier, product, or warehouse")
if st.button("Search notes", disabled=not question.strip()):
    product_context = None if selected_product == "All" else selected_product
    warehouse_context = None if selected_warehouse == "All" else selected_warehouse
    matches = search_notes(
        question,
        notes,
        as_of=cutoff,
        product_id=product_context,
        warehouse_id=warehouse_context,
    )
    if not matches:
        st.info("I couldn't find an applicable note to answer this question.")
    for match in matches:
        st.markdown(
            f"**{match['Title']}** — {match['Status']} "
            f"(score {match['Score']:.3f}; {match['Document_ID']})"
        )
        st.write(match["Excerpt"])