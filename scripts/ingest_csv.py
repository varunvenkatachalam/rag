import pandas as pd

def process_csv_data(path):
    df = pd.read_csv(path)
    listings = []
    for _, row in df.iterrows():
        content = (
            f"{row['Project Name']} located at {row['Location']} priced at ₹{row['Start Price']} "
            f"with {row['BHK']} BHK. Furnishing: {row['Furnishing']}. "
            f"Amenities: {row['Amenities']}. Nearby: {row['Nearby']}"
        )
        listings.append({
            "content": content,
            "metadata": {"type": "listing", "location": row['Location']}
        })
    return listings