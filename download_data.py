
import requests
import pandas as pd
import os

URL = "https://data.cityofnewyork.us/resource/erm2-nwe9.json"

params = {
    "$select": (
        "complaint_type,descriptor,agency,"
        "agency_name,borough,created_date,closed_date"
    ),
    "$where": (
        "descriptor IS NOT NULL "
        "AND complaint_type IS NOT NULL "
        "AND agency_name IS NOT NULL"
    ),
    "$limit": 100000,
    "$order": "created_date DESC"
}

print("Downloading civic complaint dataset...")

response = requests.get(
    URL,
    params=params,
    timeout=120
)

response.raise_for_status()

data = response.json()

df = pd.DataFrame(data)

os.makedirs("dataset", exist_ok=True)

df.to_csv(
    "dataset/civic_complaints.csv",
    index=False
)

print("Download completed!")

print("Dataset shape:", df.shape)

print("\nAvailable columns:")
print(df.columns.tolist())

print("\nFirst five records:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())
