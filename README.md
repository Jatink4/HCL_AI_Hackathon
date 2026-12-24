## Supply Chain Planner

This demo reads the workbook in `data/`, forecasts demand for each
product–warehouse pair, projects inventory for seven days, and searches
operational documents.

### Run on Windows

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run Script/app.py
```

The app expects `data/IIT_Supply_Chain_Hackathon_Dataset 1.xlsx` with the
`Demand_Inventory`, `Supplier_Deliveries`, and `Operational_Documents` sheets.

### Demand and supply assumptions

- The forecast starts the day after the latest date in the workbook.
- Customer orders are the demand target. Blank orders are filled from units
  sold only when stockout is explicitly false. Unknown demand is not used as a
  training target; the workbook currently has no stockout column.
- Missing numeric lag features are imputed from training data; this does not
  change unknown demand targets.
- A Random Forest model uses product, warehouse, weekday, promotion, lagged
  demand, and the previous seven-day average. Future promotion flags default
  to off.
- The final 14 days are used for rolling one-day-ahead validation. The app
  compares model MAE with a weighted-average baseline.
- Note search combines 40% TF-IDF keyword similarity with 60% local
  sentence-embedding similarity using `all-MiniLM-L6-v2`. The model weights
  download on the first search; notes and queries are processed locally.
- Open purchase orders promised after the cutoff are included as receipts.
  When delivered units are blank, the full ordered quantity is counted as an
  estimate and flagged in the projection.
- Suggested actions are candidates only. Verify inventory, lead time, cost,
  supplier availability, and approvals before making decisions.

Run the focused checks with:

```powershell
python -m pytest
```