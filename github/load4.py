import pandas as pd
import psycopg2
from sqlalchemy import create_engine
from datetime import timedelta
import numpy as np
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

# ----------------- 1. CONFIGURATION -----------------
# !!! REPLACE WITH YOUR ACTUAL CREDENTIALS !!!
DB_NAME = 'returnAnalysis'
DB_USER = 'postgres'
DB_PASSWORD = 'root'
DB_HOST = 'localhost'
DB_PORT = '5432'

# Name of the current table with URR/URR and user history
SOURCE_TABLE = 'features_data_final' 
# Name of the new temporary table for product history generation
TEMP_PRODUCT_TABLE = 'temp_data_with_product_history_new' 

# Number of unique products you want to become 'repeat' sellers
NUM_TARGET_PRODUCTS = 2000 
# ----------------------------------------------------

conn_str = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
engine = create_engine(conn_str)
conn = psycopg2.connect(conn_str)

print(f"Loading data from {SOURCE_TABLE} to generate product history...")

# 1. Load Data (Select all columns to ensure final table structure is complete)
query = f"SELECT * FROM {SOURCE_TABLE};"
df_original = pd.read_sql(query, conn)

# 2. Identify Target Products
# Sample products to create history for
target_products = df_original['product_id'].sample(
    n=min(NUM_TARGET_PRODUCTS, df_original['product_id'].nunique()), 
    replace=False
).tolist()
df_target_products = df_original[df_original['product_id'].isin(target_products)].copy()

print(f"Selected {len(target_products)} products for history generation.")

# 3. Generate Past Orders for Products
history_records = []
order_id_counter = 5000000 # Start new Order IDs very high to avoid conflict

for product_id in target_products:
    # Get the latest known order for this product
    original_order = df_target_products[df_target_products['product_id'] == product_id].iloc[0]
    
    # Decide how many past orders to create (1 to 3)
    num_past_orders = np.random.randint(1, 4)
    
    for i in range(1, num_past_orders + 1):
        
        past_record = original_order.copy()
        
        # --- Create Past Record ---
        
        # 1. New Order ID
        past_record['order_id'] = f'PROD_PAST_{order_id_counter}'
        order_id_counter += 1
        
        # 2. Earlier Order Date
        past_record['order_date'] = original_order['order_date'] - timedelta(days=30 * i + np.random.randint(1, 10))
        
        # 3. Return Status (60% chance of return for high-risk history)
        is_returned = np.random.choice([1, 0], p=[0.6, 0.4])
        past_record['is_returned'] = is_returned
        
        # 4. Return Date 
        if is_returned == 1:
            past_record['return_date'] = past_record['order_date'] + timedelta(days=np.random.randint(4, 11))
            past_record['return_status'] = 'Returned'
        else:
            past_record['return_date'] = pd.NaT
            past_record['return_status'] = 'Not Returned' 
        
        # RESET URR/PRP/Temporal features as they MUST be RECALCULATED
        past_record['user_past_return_rate'] = 0.0
        past_record['product_past_return_rate'] = 0.0 
        past_record['days_to_return'] = None
        
        history_records.append(past_record)

df_history_prod = pd.DataFrame(history_records)

# 4. Merge and Insert into Temporary Table
df_final_merged_prod = pd.concat([df_original, df_history_prod], ignore_index=True)

# Final type adjustments before insertion
df_final_merged_prod['return_date'] = pd.to_datetime(df_final_merged_prod['return_date'], errors='coerce').dt.normalize()
df_final_merged_prod['order_date'] = pd.to_datetime(df_final_merged_prod['order_date'], errors='coerce').dt.normalize()
df_final_merged_prod['order_id'] = df_final_merged_prod['order_id'].astype(str)

# Save to a temporary table
df_final_merged_prod.to_sql(TEMP_PRODUCT_TABLE, engine, if_exists='replace', index=False)

print(f"\nSUCCESS! Total records in {TEMP_PRODUCT_TABLE}: {len(df_final_merged_prod)}")
print("Proceed to Task 2: Recalculate URR and PRP in PostgreSQL.")
conn.close()