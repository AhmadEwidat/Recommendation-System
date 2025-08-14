import pandas as pd
import calendar
from src.db import engine

def main():
    print("🔍 Loading and cleaning behavior data...")
    query = """
    SELECT 
        b.user_id,
        u.gender,
        b.product_id,
        b.behavior_type,
        b.behavior_time,
        p.name AS product_name,
        p.category,
        p.type,
        p.price,
        p.trader_id,
        t.shop_id
    FROM Behavior b
    JOIN Product p ON b.product_id = p.product_id
    JOIN User u ON b.user_id = u.user_id
    JOIN Trader t ON p.trader_id = t.user_id
    """
    df = pd.read_sql(query, engine)
    df['behavior_time'] = pd.to_datetime(df['behavior_time'])
    df['date'] = df['behavior_time'].dt.date
    df['hour'] = df['behavior_time'].dt.hour
    df['day_of_week'] = df['behavior_time'].dt.dayofweek
    df['day_name'] = df['day_of_week'].map(lambda x: calendar.day_abbr[x])
    df.drop_duplicates(inplace=True)
    df = df[df['price'] > 0]
    print(f"✅ Cleaned data: {df.shape[0]} rows, {df.shape[1]} columns\n")

if __name__ == "__main__":
    main()
