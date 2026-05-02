# Dead Stock Detection (Flask + Pandas)

Simple web app to upload daily Excel (.xlsx), transform to product-month summary, compute ARL/IM/IL features, and classify using a placeholder 27-permutation rules stub.

## Setup

1. Create and activate a virtual environment (Windows PowerShell):
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:
```
pip install -r requirements.txt
```

## Run
```
python app.py
```
Open `http://localhost:5000` and upload your Excel file (.xlsx).

## Data expectations
The app tries to map flexible column names to a canonical schema:
- `product_id`, `product_name`
- `date` (transaction date), `purchase_date` (brought date), `expiry_date`
- `qty_out` (demand/sales/issue), `qty_in` (receipts/purchase)
- `inventory_level` (on-hand/stock/closing)

Monthly summary output per product-month includes:
- `brought_date`, `expiry_date_min`, `monthly_demand`, `average_inventory`

Feature engineering adds:
- `actual_remaining_life_days`, `annual_demand_estimate`, `inventory_movement`, `inventory_level`

Classification currently sets `dead_stock_label` to "this is rule part" except when all placeholder flags are `NDS`.

Add your 27-permutation logic inside `apply_27_permutation_rules_placeholder` in `processing.py`.








