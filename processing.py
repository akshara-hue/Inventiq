from __future__ import annotations

from datetime import date, datetime
from typing import List, Optional, Dict, Tuple

import numpy as np
import pandas as pd


# Column name candidates to improve robustness to varied input schemas
PRODUCT_ID_CANDIDATES = ["product_id", "product code", "sku", "item_id", "item code", "Product_ID"]
PRODUCT_NAME_CANDIDATES = ["product_name", "product", "item", "item name", "description", "Product_Name"]
DATE_CANDIDATES = [
    "date",
    "txn_date",
    "transaction_date",
    "posting date",
    "order_date",
    "invoice_date",
    "sales_date",
    "purchase_date",
    "created_at",
    "timestamp",
    "datetime",
    "Date",
]
QTY_CANDIDATES = ["quantity", "qty", "quantity_purchased", "Quantity_Purchased"]
PRICE_CANDIDATES = ["price", "unit_price", "Price"]


def _pick_first_existing(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
        # also try case-insensitive match
        matches = [col for col in df.columns if col.lower() == c.lower()]
        if matches:
            return matches[0]
    return None


def _require_columns(df: pd.DataFrame, columns: List[str]) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns after mapping: {missing}")


def _normalize_retail_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize retail transaction data columns to standard format."""
    col_map = {}
    pid = _pick_first_existing(df, PRODUCT_ID_CANDIDATES)
    pname = _pick_first_existing(df, PRODUCT_NAME_CANDIDATES)
    dt = _pick_first_existing(df, DATE_CANDIDATES)
    # Fallback: any column containing 'date' or 'time'
    if dt is None:
        lower_cols = {c.lower(): c for c in df.columns}
        contains_date = [orig for lower, orig in lower_cols.items() if "date" in lower or "time" in lower]
        if contains_date:
            dt = contains_date[0]
    qty = _pick_first_existing(df, QTY_CANDIDATES)
    price = _pick_first_existing(df, PRICE_CANDIDATES)

    col_map["product_id"] = pid or "product_id"
    col_map["product_name"] = pname or "product_name"
    col_map["date"] = dt or "date"
    col_map["quantity_purchased"] = qty or "quantity_purchased"
    col_map["price"] = price or "price"

    # Ensure all required columns exist (only enforce those we actually mapped)
    required_source_cols = [src for src in [col_map["product_id"], col_map["product_name"], col_map["date"], col_map["quantity_purchased"], col_map["price"]] if src is not None]
    _require_columns(df, required_source_cols)

    rename_map = {}
    if col_map["product_id"] is not None:
        rename_map[col_map["product_id"]] = "product_id"
    if col_map["product_name"] is not None:
        rename_map[col_map["product_name"]] = "product_name"
    if col_map["date"] is not None:
        rename_map[col_map["date"]] = "date"
    if col_map["quantity_purchased"] is not None:
        rename_map[col_map["quantity_purchased"]] = "quantity_purchased"
    if col_map["price"] is not None:
        rename_map[col_map["price"]] = "price"

    renamed = df.rename(columns=rename_map)

    # Parse dates
    if "date" in renamed.columns and not np.issubdtype(renamed["date"].dtype, np.datetime64):
        renamed["date"] = pd.to_datetime(renamed["date"], errors="coerce")

    # Coerce numeric fields to proper dtypes to avoid mixing strings/floats
    # Clean common formatting like commas and currency symbols
    if "quantity_purchased" in renamed.columns:
        renamed["quantity_purchased"] = pd.to_numeric(
            renamed["quantity_purchased"].astype(str).str.replace(r"[^\d\.-]", "", regex=True),
            errors="coerce",
        ).fillna(0).astype('float64')
    if "price" in renamed.columns:
        renamed["price"] = pd.to_numeric(
            renamed["price"].astype(str).str.replace(r"[^\d\.-]", "", regex=True),
            errors="coerce",
        ).fillna(0.0).astype('int64')

    # Additional optional numeric columns if present
    for alt_col in ["avg_inventory", "average_inventory"]:
        if alt_col in renamed.columns:
            renamed[alt_col] = pd.to_numeric(
                renamed[alt_col].astype(str).str.replace(r"[^\d\.-]", "", regex=True),
                errors="coerce",
            )
    for alt_col in ["annual_demand", "annual_demand_estimate"]:
        if alt_col in renamed.columns:
            renamed[alt_col] = pd.to_numeric(
                renamed[alt_col].astype(str).str.replace(r"[^\d\.-]", "", regex=True),
                errors="coerce",
            )

    # Drop rows that are invalid for core calculations
    if {"quantity_purchased", "price"}.issubset(renamed.columns):
        renamed = renamed.dropna(subset=["quantity_purchased", "price"]).copy()

    return renamed


def transform_retail_to_product_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Transform retail transaction data to product-wise summary with features.
    
    Input: Retail transaction data with Date, Product_ID, Product_Name, Quantity_Purchased, Price
    Output: Product-wise data with aggregated features
    """
    cdf = _normalize_retail_columns(df).copy()
    
    # Group by product to get product-wise summary
    product_summary = cdf.groupby(['product_id', 'product_name']).agg(
        total_quantity=('quantity_purchased', 'sum'),
        total_revenue=('price', lambda x: (x * cdf.loc[x.index, 'quantity_purchased']).sum()),
        avg_price=('price', 'mean'),
        transaction_count=('product_id', 'count'),
        first_transaction_date=('date', 'min'),
        last_transaction_date=('date', 'max')
    ).reset_index()
    
    # Calculate additional features
    product_summary['avg_quantity_per_transaction'] = product_summary['total_quantity'] / product_summary['transaction_count']
    product_summary['days_active'] = (product_summary['last_transaction_date'] - product_summary['first_transaction_date']).dt.days + 1
    
    return product_summary


def add_manual_dates(df: pd.DataFrame, manual_dates: Dict[str, Dict[str, str]]) -> pd.DataFrame:
    """Add manually provided buy_date and expiry_date for each product.
    
    Args:
        df: Product summary dataframe
        manual_dates: Dict with product_id as key and {'buy_date': 'YYYY-MM-DD', 'expiry_date': 'YYYY-MM-DD'} as value
    """
    df = df.copy()
    
    # Initialize columns
    df['buy_date'] = None
    df['expiry_date'] = None
    
    # Add manual dates
    for product_id, dates in manual_dates.items():
        mask = df['product_id'] == product_id
        if mask.any():
            df.loc[mask, 'buy_date'] = pd.to_datetime(dates.get('buy_date'))
            df.loc[mask, 'expiry_date'] = pd.to_datetime(dates.get('expiry_date'))
    
    return df


def add_feature_engineering(df: pd.DataFrame, current_date: date = None) -> pd.DataFrame:
    """Add ARL, IM, IL features for dead stock classification.
    
    Features:
    - ARL (Actual Remaining Life): Days until expiry
    - IM (Inventory Movement): Turnover ratio (annual demand / average inventory)
    - IL (Inventory Level): Current inventory level
    """
    if current_date is None:
        current_date = datetime.today().date()
    
    df = df.copy()

    # Ensure date columns exist and are datetime64
    if 'buy_date' not in df.columns:
        df['buy_date'] = pd.NaT
    if 'expiry_date' not in df.columns:
        df['expiry_date'] = pd.NaT

    # Coerce to datetime in case they are strings
    if not np.issubdtype(df['buy_date'].dtype, np.datetime64):
        df['buy_date'] = pd.to_datetime(df['buy_date'], errors='coerce')
    if not np.issubdtype(df['expiry_date'].dtype, np.datetime64):
        df['expiry_date'] = pd.to_datetime(df['expiry_date'], errors='coerce')

    # ARL: Actual Remaining Life (days until expiry)
    # Compute only where expiry_date is present; else NaN
    current_ts = pd.Timestamp(current_date)
    df['ARL_days'] = (df['expiry_date'] - current_ts).dt.days
    
    # IM: Inventory Movement (Turnover Ratio)
    # Estimate annual demand from total quantity and days active
    df['annual_demand_estimate'] = (df['total_quantity'] / df['days_active']) * 365
    
    # For simplicity, assume average inventory is total_quantity (can be adjusted)
    df['average_inventory'] = df['total_quantity']
    
    # Calculate turnover ratio
    df['IM_turnover_ratio'] = np.where(
        df['average_inventory'] > 0,
        df['annual_demand_estimate'] / df['average_inventory'],
        0
    )
    
    # IL: Inventory Level (use total quantity as proxy)
    df['IL_inventory_level'] = df['total_quantity']
    
    return df


def classify_features(df: pd.DataFrame, thresholds: Dict[str, Dict[str, float]] = None) -> pd.DataFrame:
    """Classify ARL, IM, IL features into NDS/PDS/DS categories.
    
    Args:
        df: DataFrame with ARL_days, IM_turnover_ratio, IL_inventory_level columns
        thresholds: Dict with classification thresholds
    """
    if thresholds is None:
        # Default thresholds - these should be configured based on business rules
        thresholds = {
            'ARL': {'a': 30, 'b': 90},  # a=30 days, b=90 days
            'IM': {'c': 2, 'd': 6},     # c=2, d=6 turnover ratio
            'IL': {'e': 10, 'f': 50}    # e=10 units, f=50 units
        }
    
    df = df.copy()
    
    # Classify ARL; preserve NaN when ARL_days is missing
    df['ARL_classified'] = np.where(
        df['ARL_days'].isna(), None,
        np.where(
            df['ARL_days'] >= thresholds['ARL']['b'], 'NDS',
            np.where(df['ARL_days'] >= thresholds['ARL']['a'], 'PDS', 'DS')
        )
    )
    
    # Classify IM
    df['IM_classified'] = np.where(
        df['IM_turnover_ratio'] > thresholds['IM']['d'], 'NDS',
        np.where(df['IM_turnover_ratio'] > thresholds['IM']['c'], 'PDS', 'DS')
    )
    
    # Classify IL
    df['IL_classified'] = np.where(
        df['IL_inventory_level'] < thresholds['IL']['e'], 'NDS',
        np.where(df['IL_inventory_level'] <= thresholds['IL']['f'], 'PDS', 'DS')
    )
    
    return df


def apply_27_permutation_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the 27 permutation rules for final dead stock classification.
    
    Based on the 27 combinations of ARL, IM, IL classifications.
    """
    df = df.copy()
    
    # Define the 27 rules based on the classification table
    rules = {
        # ARL=NDS, IM=NDS combinations
        ('NDS', 'NDS', 'NDS'): ('NDS', 'All are NDS.'),
        ('NDS', 'NDS', 'PDS'): ('NDS', 'Fast Moving and Far from Expiry items can compensate for Moderate IL.'),
        ('NDS', 'NDS', 'DS'): ('NDS', 'Fast Moving and Far from Expiry items can compensate for High IL.'),
        
        # ARL=NDS, IM=PDS combinations
        ('NDS', 'PDS', 'NDS'): ('NDS', 'Far from Expiry and Low IL can compensate for Slow Moving.'),
        ('NDS', 'PDS', 'PDS'): ('PDS', 'The combination might yield to excess stocks.'),
        ('NDS', 'PDS', 'DS'): ('PDS', 'Although Far from Expiry, it has High IL and is Slow Moving.'),
        
        # ARL=NDS, IM=DS combinations
        ('NDS', 'DS', 'NDS'): ('PDS', 'Non Moving already; stocks will remain since there is no stock movement.'),
        ('NDS', 'DS', 'PDS'): ('PDS', 'Non Moving already; stocks will remain since there is no stock movement.'),
        ('NDS', 'DS', 'DS'): ('PDS', 'Non Moving already; stocks will remain since there is no stock movement.'),
        
        # ARL=PDS, IM=NDS combinations
        ('PDS', 'NDS', 'NDS'): ('NDS', 'Fast Moving and Low IL can compensate for Near Expiry.'),
        ('PDS', 'NDS', 'PDS'): ('PDS', 'The combination might yield to excess stocks.'),
        ('PDS', 'NDS', 'DS'): ('PDS', 'Although Fast Moving, it has High IL and is Near Expiry.'),
        
        # ARL=PDS, IM=PDS combinations
        ('PDS', 'PDS', 'NDS'): ('PDS', 'The combination might yield to excess stocks.'),
        ('PDS', 'PDS', 'PDS'): ('PDS', 'The combination might yield to excess stocks.'),
        ('PDS', 'PDS', 'DS'): ('PDS', 'The combination might yield to excess stocks.'),
        
        # ARL=PDS, IM=DS combinations
        ('PDS', 'DS', 'NDS'): ('PDS', 'Non Moving already; stocks will remain since there is no stock movement.'),
        ('PDS', 'DS', 'PDS'): ('PDS', 'Non Moving already; stocks will remain since there is no stock movement.'),
        ('PDS', 'DS', 'DS'): ('PDS', 'Non Moving already; stocks will remain since there is no stock movement.'),
        
        # ARL=DS, IM=NDS combinations
        ('DS', 'NDS', 'NDS'): ('PDS', 'Non Moving already; stocks will remain since there is no stock movement.'),
        ('DS', 'NDS', 'PDS'): ('DS', 'It is expired.'),
        ('DS', 'NDS', 'DS'): ('DS', 'It is expired.'),
        
        # ARL=DS, IM=PDS combinations
        ('DS', 'PDS', 'NDS'): ('DS', 'Non Moving already; stocks will remain since there is no stock movement.'),
        ('DS', 'PDS', 'PDS'): ('DS', 'Non Moving already; stocks will remain since there is no stock movement.'),
        ('DS', 'PDS', 'DS'): ('DS', 'Non Moving already; stocks will remain since there is no stock movement.'),
        
        # ARL=DS, IM=DS combinations
        ('DS', 'DS', 'NDS'): ('DS', 'All are DS and it is expired.'),
        ('DS', 'DS', 'PDS'): ('DS', 'All are DS and it is expired.'),
        ('DS', 'DS', 'DS'): ('DS', 'All are DS and it is expired.'),
    }
    
    # Apply rules
    final_classifications = []
    justifications = []
    
    for _, row in df.iterrows():
        arl = row['ARL_classified']
        im = row['IM_classified']
        il = row['IL_classified']
        
        # Handle missing values
        if pd.isna(arl) or pd.isna(im) or pd.isna(il):
            final_classifications.append('UNKNOWN')
            justifications.append('Missing classification data')
        else:
            rule_key = (arl, im, il)
            if rule_key in rules:
                classification, justification = rules[rule_key]
                final_classifications.append(classification)
                justifications.append(justification)
            else:
                final_classifications.append('UNKNOWN')
                justifications.append('No rule found for this combination')
    
    df['final_classification'] = final_classifications
    df['justification'] = justifications
    
    return df


def process_retail_data(df: pd.DataFrame, manual_dates: Dict[str, Dict[str, str]] = None, 
                       current_date: date = None, thresholds: Dict[str, Dict[str, float]] = None) -> pd.DataFrame:
    """Complete pipeline to process retail data and classify dead stock.
    
    Args:
        df: Retail transaction dataframe
        manual_dates: Manual buy_date and expiry_date for products
        current_date: Current date for ARL calculation
        thresholds: Classification thresholds
    
    Returns:
        DataFrame with final dead stock classifications
    """
    if current_date is None:
        current_date = datetime.today().date()
    
    # Step 1: Transform retail data to product summary
    product_summary = transform_retail_to_product_summary(df)
    
    # Step 2: Add manual dates if provided
    if manual_dates:
        product_summary = add_manual_dates(product_summary, manual_dates)
    
    # Step 3: Add feature engineering
    features_df = add_feature_engineering(product_summary, current_date)
    
    # Step 4: Classify features
    classified_features = classify_features(features_df, thresholds)
    
    # Step 5: Apply 27 permutation rules
    final_df = apply_27_permutation_rules(classified_features)
    
    return final_df


# Legacy functions for backward compatibility
def transform_to_product_month_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Legacy function - redirects to new retail processing."""
    return transform_retail_to_product_summary(df)


def add_feature_engineering_legacy(summary_df: pd.DataFrame, current_date: date) -> pd.DataFrame:
    """Legacy function - redirects to new feature engineering."""
    return add_feature_engineering(summary_df, current_date)


def apply_27_permutation_rules_placeholder(features_df: pd.DataFrame) -> pd.DataFrame:
    """Legacy function - redirects to new rule application."""
    return apply_27_permutation_rules(features_df)