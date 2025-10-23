import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
import xgboost as xgb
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
MODEL_FILE = 'champion_xgb_model_VLAST_CLEAN_ULTRA.joblib' # New, clean model file name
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

def train_maximal_champion(X, y):
    """Trains and saves the new, maximal XGBoost model."""
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    model = xgb.XGBClassifier(objective='binary:logistic', 
        eval_metric='logloss', 
        random_state=42, 
        
        # Key Tuning Parameters
        n_estimators=500,         # Increased iterations
        learning_rate=0.01,       # Slower learning
        max_depth=4,            # Moderate tree depth for 7 features
        gamma=0.2,                # Minimum loss reduction for splitting
        subsample=0.8,            # Use 80% of data for each tree
        colsample_bytree=0.8,     # Use 80% of features for each tree
        reg_alpha=0.005)
    
    print(f"\n--- Training New MAXIMAL CLEAN Model ({X.shape[1]} Features) ---")
    model.fit(X_train, y_train)
    
    # Save the model file
    joblib.dump(model, MODEL_FILE)
    print(f"\n*** FINAL CLEAN MODEL SAVED: {MODEL_FILE} ***")
    
    # Return metrics for confirmation
    y_pred = model.predict(X_test)
    print(f"Test Accuracy (Clean Model): {accuracy_score(y_test, y_pred):.4f}")


# --- MAIN EXECUTION ---
if __name__ == '__main__':
    X_max, y_max = load_and_prepare_clean_features()
    
    if X_max is not None and not X_max.empty:
        train_maximal_champion(X_max, y_max)