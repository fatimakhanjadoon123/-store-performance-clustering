"""
generate_sample_data.py
------------------------
Generates a realistic sample dataset of retail store performance metrics.
Run this once to create 'store_data.csv', which the main app can load.

Fatima Shafiq | Mtech-AI26084
Project: Store Performance Clustering (v3) - Enterprise Edition
"""

import numpy as np
import pandas as pd

np.random.seed(42)

NUM_STORES = 60
REGIONS = ["North", "South", "East", "West", "Central"]

tiers = np.random.choice(["High", "Medium", "Low"], size=NUM_STORES, p=[0.3, 0.45, 0.25])

records = []
for i, tier in enumerate(tiers, start=1):
    store_id = f"ST-{i:03d}"
    store_name = f"Store {i:03d}"
    region = np.random.choice(REGIONS)

    if tier == "High":
        monthly_sales = np.random.normal(850, 60)
        foot_traffic = np.random.normal(1400, 120)
        avg_basket_size = np.random.normal(2200, 150)
        return_rate = np.random.normal(2.0, 0.5)
        employee_count = np.random.randint(18, 26)
        store_size_sqft = np.random.normal(4200, 300)
    elif tier == "Medium":
        monthly_sales = np.random.normal(500, 50)
        foot_traffic = np.random.normal(900, 100)
        avg_basket_size = np.random.normal(1500, 130)
        return_rate = np.random.normal(4.0, 0.7)
        employee_count = np.random.randint(10, 18)
        store_size_sqft = np.random.normal(2800, 250)
    else:
        monthly_sales = np.random.normal(220, 40)
        foot_traffic = np.random.normal(450, 80)
        avg_basket_size = np.random.normal(900, 100)
        return_rate = np.random.normal(6.5, 1.0)
        employee_count = np.random.randint(4, 10)
        store_size_sqft = np.random.normal(1600, 200)

    records.append({
        "Store_ID": store_id,
        "Store_Name": store_name,
        "Region": region,
        "Monthly_Sales_K": round(max(monthly_sales, 20), 1),
        "Foot_Traffic": int(max(foot_traffic, 50)),
        "Avg_Basket_Size": round(max(avg_basket_size, 100), 1),
        "Return_Rate_Pct": round(max(return_rate, 0.1), 2),
        "Employee_Count": int(employee_count),
        "Store_Size_Sqft": int(max(store_size_sqft, 500)),
    })

df = pd.DataFrame(records)
df.to_csv("store_data.csv", index=False)
print(f"Generated store_data.csv with {len(df)} stores.")
print(df.head())
