from __future__ import annotations

import os
import json
from datetime import datetime, date
from typing import Dict, Any

from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
import pandas as pd

from processing import process_retail_data


def create_app() -> Flask:
    app = Flask(__name__)
    app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret")

    @app.get("/")
    def upload_form():
        return render_template("upload.html")

    @app.post("/process")
    def process_file():
        file = request.files.get("file")
        if file is None or file.filename == "":
            flash("Please select an Excel file (.xlsx)")
            return redirect(url_for("upload_form"))

        try:
            # Read Excel content
            df = pd.read_excel(file, engine="openpyxl")
            
            # Store the processed data in session for manual date entry
            session_data = {
                'raw_data': df.to_dict(orient='records'),
                'columns': list(df.columns),
                'product_summary': None
            }
            
            # Process the data to get product summary
            product_summary = process_retail_data(df)
            session_data['product_summary'] = product_summary.to_dict(orient='records')
            
            # Store in session (in production, use proper session storage)
            app.config['session_data'] = session_data
            
            return render_template("manual_dates.html",
                                 products=product_summary[['product_id', 'product_name']].to_dict(orient='records'),
                                 product_count=len(product_summary),
                                 now=datetime.now())

        except Exception as exc:
            flash(f"Failed to process file: {exc}")
            return redirect(url_for("upload_form"))

    @app.post("/add_dates")
    def add_manual_dates():
        try:
            # Get manual dates from form
            manual_dates = {}
            for key, value in request.form.items():
                if key.startswith('buy_date_'):
                    product_id = key.replace('buy_date_', '')
                    if product_id not in manual_dates:
                        manual_dates[product_id] = {}
                    manual_dates[product_id]['buy_date'] = value
                elif key.startswith('expiry_date_'):
                    product_id = key.replace('expiry_date_', '')
                    if product_id not in manual_dates:
                        manual_dates[product_id] = {}
                    manual_dates[product_id]['expiry_date'] = value

            # Get thresholds from form
            thresholds = {
                'ARL': {
                    'a': float(request.form.get('arl_a', 30)),
                    'b': float(request.form.get('arl_b', 90))
                },
                'IM': {
                    'c': float(request.form.get('im_c', 2)),
                    'd': float(request.form.get('im_d', 6))
                },
                'IL': {
                    'e': float(request.form.get('il_e', 10)),
                    'f': float(request.form.get('il_f', 50))
                }
            }

            # Get current date
            current_date = datetime.strptime(request.form.get('current_date', datetime.today().strftime('%Y-%m-%d')), '%Y-%m-%d').date()

            # Get session data
            session_data = app.config.get('session_data', {})
            if not session_data:
                flash("No data found. Please upload file again.")
                return redirect(url_for("upload_form"))

            # Reconstruct dataframe
            raw_df = pd.DataFrame(session_data['raw_data'])
            
            # Process with manual dates and thresholds
            final_df = process_retail_data(
                raw_df, 
                manual_dates=manual_dates,
                current_date=current_date,
                thresholds=thresholds
            )

            # Prepare results
            results = {
                'total_products': len(final_df),
                'nds_count': len(final_df[final_df['final_classification'] == 'NDS']),
                'pds_count': len(final_df[final_df['final_classification'] == 'PDS']),
                'ds_count': len(final_df[final_df['final_classification'] == 'DS']),
                'unknown_count': len(final_df[final_df['final_classification'] == 'UNKNOWN']),
                'data': final_df.to_dict(orient='records'),
                'columns': list(final_df.columns)
            }

            return render_template("results.html", results=results)

        except Exception as exc:
            flash(f"Failed to process with manual dates: {exc}")
            return redirect(url_for("upload_form"))

    @app.get("/api/products")
    def get_products():
        """API endpoint to get product list for AJAX requests."""
        session_data = app.config.get('session_data', {})
        if not session_data or 'product_summary' not in session_data:
            return jsonify({'error': 'No data available'}), 400
        
        products = pd.DataFrame(session_data['product_summary'])
        return jsonify(products[['product_id', 'product_name']].to_dict(orient='records'))

    @app.get("/api/sample_data")
    def get_sample_data():
        """API endpoint to get sample data for testing."""
        sample_data = {
            'Date': ['2025-01-01', '2025-01-01', '2025-01-02', '2025-01-02', '2025-01-03', '2025-01-03', '2025-01-03'],
            'Product_ID': ['P001', 'P002', 'P001', 'P003', 'P004', 'P005', 'P006'],
            'Product_Name': ['Rice Bag', 'Sugar Packet', 'Rice Bag', 'Cooking Oil', 'Wheat Flour', 'Detergent', 'Tea Powder'],
            'Quantity_Purchased': [2, 1, 5, 1, 3, 2, 1],
            'Price': [550, 60, 550, 180, 250, 150, 120]
        }
        return jsonify(sample_data)

    @app.get("/inspect_dataset")
    def inspect_dataset():
        """Inspect local Excel dataset for compatibility and run a quick processing check."""
        try:
            dataset_path = os.path.join(os.path.dirname(__file__), "retail_day_to_day_dataset_1500_compatible.xlsx")
            if not os.path.exists(dataset_path):
                return jsonify({"error": "Dataset file not found", "path": dataset_path}), 404

            df = pd.read_excel(dataset_path, engine="openpyxl")
            info = {
                "path": dataset_path,
                "row_count": int(df.shape[0]),
                "columns": list(df.columns),
                "sample_rows": df.head(10).to_dict(orient="records"),
            }

            # Try processing without manual dates to validate schema mapping
            try:
                processed = process_retail_data(df)
                info["processing"] = {
                    "ok": True,
                    "product_count": int(processed.shape[0]),
                    "columns": list(processed.columns),
                }
            except Exception as proc_exc:
                info["processing"] = {
                    "ok": False,
                    "error": str(proc_exc),
                }

            return jsonify(info)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

    @app.get("/download_sample")
    def download_sample():
        """Download sample Excel file."""
        sample_data = {
            'Date': ['2025-01-01', '2025-01-01', '2025-01-02', '2025-01-02', '2025-01-03', '2025-01-03', '2025-01-03', '2025-01-04', '2025-01-04', '2025-01-04'],
            'Product_ID': ['P001', 'P002', 'P001', 'P003', 'P004', 'P005', 'P006', 'P007', 'P008', 'P009'],
            'Product_Name': ['Rice Bag', 'Sugar Packet', 'Rice Bag', 'Cooking Oil', 'Wheat Flour', 'Detergent', 'Tea Powder', 'Biscuit Pack', 'Soap Bar', 'Shampoo Bottle'],
            'Quantity_Purchased': [2, 1, 5, 1, 3, 2, 1, 4, 2, 1],
            'Price': [550, 60, 550, 180, 250, 150, 120, 40, 30, 90]
        }
        
        df = pd.DataFrame(sample_data)
        df['Date'] = pd.to_datetime(df['Date'])
        
        # Create Excel file in memory
        from io import BytesIO
        output = BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name='Retail_Data', index=False)
        
        output.seek(0)
        
        from flask import send_file
        return send_file(
            output,
            as_attachment=True,
            download_name='sample_retail_data.xlsx',
            mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
        )

    return app


if __name__ == "__main__":
    # For local development
    app = create_app()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5001)), debug=True)