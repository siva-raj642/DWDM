import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression # Algorithm other than XGBoost
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import joblib
import warnings
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Ensure necessary NLTK data is downloaded (run locally if failed)
# nltk.download('stopwords', quiet=True)
# nltk.download('wordnet', quiet=True)

warnings.filterwarnings("ignore")

# ----------------- 1. CONFIGURATION -----------------
DB_NAME = 'returnAnalysis'
DB_USER = 'postgres'
DB_PASSWORD = 'root'
DB_HOST = 'localhost'
DB_PORT = '5432'
SOURCE_TABLE = 'features_data_final3' # Final table with all data
MODEL_FILE_NLP = 'nlp_classifier_model.joblib' 
VECTORIZER_FILE = 'nlp_vectorizer.joblib'
# ----------------------------------------------------

# --- TEXT PREPROCESSING TOOLS ---
STOPWORDS = set(stopwords.words('english'))
LEMMA = WordNetLemmatizer()

def preprocess_text(text):
    """Converts text to clean root words for TF-IDF."""
    if pd.isna(text) or text is None:
        return ""
    
    text = str(text).lower()
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Remove stopwords and apply lemmatization
    tokens = text.split()
    tokens = [LEMMA.lemmatize(word) for word in tokens if word not in STOPWORDS]
    return " ".join(tokens)

def load_and_prepare_nlp_data():
    """Loads and creates labeled data for NLP classification."""
    try:
        conn_str = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
        engine = create_engine(conn_str)
        df = pd.read_sql(f"SELECT return_reason, is_returned FROM {SOURCE_TABLE} WHERE return_reason IS NOT NULL;", engine)
    except Exception as e:
        print(f"Error loading data: {e}")
        return None
    
    # Filter only for returned items that have a reason
    df = df[df['is_returned'] == 1].copy()

    # Create simplified categories (simulating the 'labeled data' step)
    df['reason_category'] = df['return_reason'].apply(lambda x: str(x).lower())
    
    # Simplify common return reasons into major categories
    df['reason_category'] = np.select(
        [
            df['reason_category'].str.contains('size|fit', na=False),
            df['reason_category'].str.contains('wrong|item|miss', na=False),
            df['reason_category'].str.contains('late|delivery|ship', na=False),
            df['reason_category'].str.contains('damaged|defect|quality|broken', na=False)
        ],
        [
            'Size/Fit Issue', 
            'Wrong/Missing Item', 
            'Delivery Delay', 
            'Quality/Defect'
        ],
        default='Customer Changed Mind' # Default category for all others
    )
    
    # Apply text preprocessing
    df['clean_reason'] = df['return_reason'].apply(preprocess_text)
    
    # Filter out empty strings after cleaning
    df_clean = df[df['clean_reason'] != ""].copy()
    
    print(f"NLP Data Prepared. Total labeled samples: {len(df_clean)}")
    return df_clean

def train_nlp_model(df):
    """Trains the NLP pipeline (TF-IDF + Logistic Regression)."""
    
    X = df['clean_reason']
    y = df['reason_category']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Create the pipeline: TF-IDF vectorizer followed by Logistic Regression
    nlp_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer()),
        ('classifier', LogisticRegression(random_state=42, solver='liblinear'))
    ])
    
    # Train model
    nlp_pipeline.fit(X_train, y_train)
    
    # Evaluate
    y_pred = nlp_pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    # Save the entire pipeline (model + vectorizer)
    joblib.dump(nlp_pipeline, MODEL_FILE_NLP)
    
    print(f"\nNLP Pipeline Trained. Accuracy on Test Set: {accuracy:.4f}")
    print(f"Model saved to {MODEL_FILE_NLP}")
    
    return nlp_pipeline


# --- MAIN EXECUTION ---
if __name__ == '__main__':
    # Due to NLTK, run the download command if you get errors locally
    # nltk.download('stopwords', quiet=True)
    # nltk.download('wordnet', quiet=True)
    
    df_nlp = load_and_prepare_nlp_data()
    if df_nlp is not None and not df_nlp.empty:
        train_nlp_model(df_nlp)
