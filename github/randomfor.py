import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
# from sklearn.neural_network import MLPClassifier # Not used, can be commented out
# import xgboost as xgb # Removed
import joblib 
import warnings
import psycopg2 
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# ----------------- 1. CONFIGURATION -----------------
DB_NAME = 'returnAnalysis'
DB_USER = 'postgres'
DB_PASSWORD = 'root'
DB_HOST = 'localhost'
DB_PORT = '5432'
SOURCE_TABLE = 'features_data_final3' # Final verified table
MODEL_FILE = 'champion_rf_model_VLAST_CLEAN_FOREST.joblib' # Random Forest model file name
# ----------------------------------------------------

def load_and_prepare_clean_features():
    """Loads data, filters out intermediate columns, and prepares features."""
    try:
        conn_str = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
        engine = create_engine(conn_str)
        df = pd.read_sql(f"SELECT * FROM {SOURCE_TABLE};", engine)
    except Exception as e:
        print(f"Error loading data: {e}")
        return None, None

    df['is_returned'] = df['is_returned'].astype(int)
    
    # --- CRITICAL FIX: EXCLUDE ALL INTERMEDIATE AND IDENTIFIER COLUMNS ---
    EXCLUDE_FINAL = [
        'order_id', 'product_id', 'user_id', 'order_date', 'return_date', 
        'return_reason', 'return_status', 'is_returned', 
        'running_user_returns', 'running_user_orders', 'running_product_returns', 'running_product_orders' 
    ]
    
    # 1. Identify all non-excluded columns
    FEATURE_COLS = [col for col in df.columns if col not in EXCLUDE_FINAL]
    
    # 2. Separate Categorical Features for Encoding
    categorical_cols = [col for col in FEATURE_COLS if df[col].dtype == 'object']
    
    # 3. Encode all categorical data
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    # 4. Define X (Final Feature Matrix)
    X = df_encoded.drop(columns=[col for col in EXCLUDE_FINAL] + ['is_returned'], errors='ignore')
    
    # Final cleanup: select only numeric types and fill remaining NaNs
    X = X.select_dtypes(include=np.number).fillna(0)
    y = df_encoded['is_returned']
    
    print(f"Features prepared. Total columns for training: {X.shape[1]}")
    
    return X, y

def train_and_evaluate_random_forest(X, y):
    """Trains and saves the Random Forest model."""

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Tuned parameters for Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=500,          # Significantly increased number of trees 🌳🌳🌳
        max_depth=15,              # Increased maximum depth
        min_samples_split=2,       # Relaxed split requirement
        min_samples_leaf=1,        # Relaxed leaf requirement
        max_features=0.7,          # Use 70% of features for each tree
        class_weight='balanced',   
        random_state=42,
        n_jobs=-1                 # Use all available cores
    )

    print(f"\n--- Training Random Forest Model ({X.shape[1]} Features) ---")
    rf_model.fit(X_train, y_train)

    # Save the model file
    joblib.dump(rf_model, MODEL_FILE)
    print(f"\n*** FINAL RANDOM FOREST MODEL SAVED: {MODEL_FILE} ***")

    # Evaluate metrics
    y_pred = rf_model.predict(X_test)
    y_proba = rf_model.predict_proba(X_test)[:, 1]

    print(f"\nRANDOM FOREST RESULTS:")
    print(f"Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Test Recall: {recall_score(y_test, y_pred):.4f}")
    print(f"Test F1 Score: {f1_score(y_test, y_pred):.4f}")
    print(f"Test ROC AUC: {roc_auc_score(y_test, y_proba):.4f}")

# --- MAIN EXECUTION ---
if __name__ == '__main__':
    X_max, y_max = load_and_prepare_clean_features()
    
    if X_max is not None and not X_max.empty:
        # Train and evaluate the Random Forest model
        train_and_evaluate_random_forest(X_max, y_max)