from pathlib import Path
import pandas as pd
DATA_FILE=(
    Path(__file__).resolve().parent.parent
    / "data"
    / "IIT_Supply_Chain_Hackathon_Dataset 1.xlsx"
)

SHEETS={
    "Demand_Inventory":{
        "required":{
            "Date", "Product_ID", "Warehouse_ID", "Customer_Orders", "Units_Sold", "Opening_Stock", "Units_Received", "Closing_Stock","Promotion_Flag",
        },
        "dates": ["Date"],
        "numbers":["Customer_Orders", "Units_Sold", "Opening_Stock","Units_Received", "Closing_Stock", "Unit_Price_INR","Promotion_Flag",
        ],
    },
    "Supplier_Deliveries":{
        "required": { "PO_ID", "Supplier_ID", "Product_ID", "Warehouse_ID","Promised_Date", "Ordered_Units", "Delivered_Units",  "Delivery_Status",
        },
        "dates": ["Order_Date", "Promised_Date", "Actual_Delivery_Date"],
        "numbers": ["Ordered_Units", "Delivered_Units", "Unit_Cost_INR"],
    },
    "Operational_Documents":{
        "required": {"Document_ID", "Title", "Effective_Date","Product_or_Supplier", "Status", "Document_Text",
        },
        "dates": ["Effective_Date"],
    },
}

def _clean_sheet(name, source):
    frame=source.copy()
    frame.columns=[str(column).strip() for column in frame.columns]
    missing=SHEETS[name]["required"] - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing columns:{','.join(sorted(missing))}")
    for column in frame.select_dtypes(include=["object","string"]).columns:
        frame[column]=frame[column].map(
            lambda value: value.strip() if isinstance(value, str) else value
        )
        frame[column]=frame[column].replace("", pd.NA)
    frame=frame.dropna(how="all").reset_index(drop=True)
    for column in SHEETS[name]["dates"]:
        if column in frame:
            frame[column]=pd.to_datetime(frame[column], errors="coerce")
    for column in SHEETS[name]["numbers"]:
        if column in frame:
            values=frame[column].astype("string").str.replace(
                ",", "", regex=False
            )
            frame[column]=pd.to_numeric(values, errors="coerce")
    return frame

def clean_data(sheets):
    missing=set(SHEETS)-set(sheets)
    if missing:
        raise ValueError(f"Workbook is missing sheets: {','.join(sorted(missing))}")
    cleaned={name: _clean_sheet(name, sheets[name]) for name in SHEETS}
    inventory=cleaned["Demand_Inventory"]
    if "Stockout" not in inventory:
        inventory["Stockout"]=pd.Series(
            pd.NA, index=inventory.index, dtype="boolean"
        )
    else:
        stockout=inventory["Stockout"].astype("string").str.strip().str.lower()
        inventory["Stockout"]=stockout.map({
            "true":True,"yes": True, "1": True,
            "false": False, "no": False, "0": False,
        }).astype("boolean")

    inventory["Demand"]=inventory["Customer_Orders"]
    use_sales=(
        inventory["Demand"].isna()
        & inventory["Stockout"].eq(False).fillna(False)
    )
    inventory.loc[use_sales,"Demand"]=inventory.loc[use_sales,"Units_Sold"]
    return cleaned

def load_data(file_path=DATA_FILE):
    """Load the Excel workbook and return cleaned DataFrames by sheet name."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Workbook not found: {path}")
    return clean_data(pd.read_excel(path, sheet_name=None))