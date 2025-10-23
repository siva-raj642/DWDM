import streamlit as st
import pandas as pd
import numpy as np
import joblib
import warnings
import time
import matplotlib.pyplot as plt
import seaborn as sns
import string
import nltk
from sqlalchemy import create_engine

# ------------------ CONFIGURATION ------------------
warnings.filterwarnings("ignore")

# NLTK Setup
try:
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    STOPWORDS = set(stopwords.words('english'))
    LEMMA = WordNetLemmatizer()
except LookupError:
    STOPWORDS = set()
    LEMMA = None

# ML Models
MODEL_FILE_XGB = 'champion_xgb_model_VLAST_CLEAN.joblib'
MODEL_FILE_NLP = 'nlp_classifier_model.joblib'
ADJUSTED_THRESHOLD = 0.70

# PostgreSQL
DB_NAME = 'returnAnalysis'
DB_USER = 'postgres'
DB_PASSWORD = 'root'
DB_HOST = 'localhost'
DB_PORT = '5432'
SOURCE_TABLE = 'features_data_final3'

# ====================================================================
#                      UTILITY FUNCTIONS: XGBoost
# ====================================================================
@st.cache_resource
def load_champion_model():
    try:
        model = joblib.load(MODEL_FILE_XGB)
        feature_list = model.feature_names_in_.tolist()
        return model, feature_list
    except FileNotFoundError:
        st.error(f"XGBoost model file '{MODEL_FILE_XGB}' not found.")
        return None, None

def predict_new_order(model, feature_list, input_data_df):
    try:
        input_for_prediction = input_data_df.reindex(columns=feature_list, fill_value=0.0)
        prediction_proba = model.predict_proba(input_for_prediction.astype(float))
        risk_score = prediction_proba[0][1]
        if risk_score >= ADJUSTED_THRESHOLD:
            return "CRITICAL RISK", "#FF0000", risk_score
        elif 0.50 <= risk_score < ADJUSTED_THRESHOLD:
            return "SAFE (Neutral Risk)", "orange", risk_score
        else:
            return "VERY LOW RISK", "#4CAF50", risk_score
    except Exception as e:
        st.error(f"Prediction Execution Failed: {e}")
        return "ERROR", "#FF0000", 0.0

# ====================================================================
#                      UTILITY FUNCTIONS: NLP
# ====================================================================
@st.cache_resource
def load_nlp_pipeline():
    try:
        pipeline = joblib.load(MODEL_FILE_NLP)
        return pipeline
    except FileNotFoundError:
        st.error(f"NLP model file '{MODEL_FILE_NLP}' not found.")
        return None

def preprocess_text(text):
    if pd.isna(text) or text is None or not LEMMA:
        return ""
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = text.split()
    tokens = [LEMMA.lemmatize(word) for word in tokens if word not in STOPWORDS]
    return " ".join(tokens)

# ====================================================================
#                      UTILITY FUNCTIONS: RETURN ANALYSIS
# ====================================================================
@st.cache_data
def load_and_prepare_return_data():
    try:
        conn_str = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
        engine = create_engine(conn_str)
        query = f"SELECT product_category, return_reason, is_returned FROM {SOURCE_TABLE};"
        df = pd.read_sql(query, engine)
        df['return_reason'] = df['return_reason'].fillna('NoReasonGiven')
        df.dropna(subset=['product_category'], inplace=True)
        return df
    except Exception as e:
        st.error(f"Could not load data from PostgreSQL. Error: {e}")
        return None

def plot_reason_pie_chart(df, selected_category):
    if selected_category == "Overall":
        df_filtered = df.copy()
        chart_title = "Overall Distribution of All Return Reasons"
    else:
        df_filtered = df[df['product_category'] == selected_category].copy()
        chart_title = f"Return Reasons for: {selected_category}"

    reason_counts = df_filtered[df_filtered['return_reason'] != 'NoReasonGiven']['return_reason'].value_counts().head(5)
    if reason_counts.empty:
        st.warning(f"No specific return reasons found for {selected_category}.")
        return

    if len(reason_counts) == 5:
        other_count = df_filtered.shape[0] - reason_counts.sum()
        if other_count > 0:
            reason_counts['Other Reasons'] = other_count

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.pie(reason_counts.values, labels=reason_counts.index, autopct='%1.1f%%',
           startangle=90, textprops={'fontsize': 12}, wedgeprops={'edgecolor':'black', 'linewidth':0.5})
    ax.set_title(chart_title, fontsize=16)
    st.pyplot(fig)

def plot_return_vs_nonreturn(df, selected_category):
    if selected_category == "Overall":
        df_filtered = df.copy()
        chart_title = "Overall Return vs Non-Return Distribution"
    else:
        df_filtered = df[df['product_category'] == selected_category].copy()
        chart_title = f"Return vs Non-Return: {selected_category}"

    counts = df_filtered['is_returned'].value_counts()
    counts.index = counts.index.map({0: "Non-Returned", 1: "Returned"})
    
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.pie(counts.values, labels=counts.index, autopct='%1.1f%%',
           startangle=90, colors=['#4CAF50', '#FF5722'], wedgeprops={'edgecolor':'black', 'linewidth':0.5})
    ax.set_title(chart_title, fontsize=16)
    st.pyplot(fig)

# ====================================================================
#                      STREAMLIT PAGES
# ====================================================================
def page_return_predictor():
    st.title("🛒 Live E-commerce Return Predictor (Objective 1)")
    st.markdown("### Final Prediction Interface (Clean Features)")
    champion_model, feature_list = load_champion_model()
    if champion_model and feature_list:
        user_inputs = {}
        st.header("1. Enter Transaction Details")
        numeric_features = [f for f in feature_list if any(k in f for k in ['rate', 'price', 'discount', 'day_of_week'])]
        binary_features = [f for f in feature_list if f not in numeric_features]

        st.subheader("Key Rates and Continuous Variables")
        cols_num = st.columns(4)
        numeric_defaults = {'user_past_return_rate': 0.15, 'product_past_return_rate': 0.45,
                            'discount_percent': 5.0, 'product_price': 50.0, 'order_day_of_week': 3.0,
                            'discount_applied': 5.0}
        for i, feature in enumerate(numeric_features):
            is_rate = 'rate' in feature
            max_val = 1.0 if is_rate else 1000.0
            step_val = 0.01 if is_rate else 1.0
            default_val = float(numeric_defaults.get(feature, 0.0))
            with cols_num[i % 4]:
                user_inputs[feature] = st.number_input(
                    feature.replace('_', ' ').title(),
                    min_value=0.0, max_value=max_val, value=default_val, step=step_val,
                    key=f'input_{feature}'
                )

        st.markdown("---")
        st.subheader("Categorical Selection (Binary Inputs)")
        num_binary_cols = min(len(binary_features), 5)
        cols_binary = st.columns(num_binary_cols)
        st.markdown("_Select **TRUE** for all relevant characteristics of this transaction._")
        for i, feature in enumerate(binary_features):
            parts = feature.split('_')
            label = f"{parts[-2].title()}: {parts[-1].title()}" if len(parts) > 2 else feature.title()
            with cols_binary[i % num_binary_cols]:
                is_selected = st.checkbox(label, key=f'check_{feature}')
                user_inputs[feature] = 1.0 if is_selected else 0.0

        st.markdown("---")
        if st.button("Generate Final Prediction", type="primary"):
            final_input_df = pd.DataFrame(0.0, index=[0], columns=feature_list)
            for name, value in user_inputs.items():
                value_to_use = 1 - float(value) if name == 'product_past_return_rate' else float(value)
                if name in final_input_df.columns:
                    final_input_df.loc[0, name] = value_to_use
            with st.spinner('Calculating Risk Score...'):
                status, color, prob = predict_new_order(champion_model, feature_list, final_input_df)
            st.subheader("Prediction Result:")
            st.markdown(f"<h1 style='color:{color};'>{status} ({prob*100:.1f}%)</h1>", unsafe_allow_html=True)

def page_reason_classifier():
    st.title("🗣️ Return Reason Classification (Objective 2 - NLP)")
    st.markdown("---")
    st.markdown("This tool uses an **NLP Classifier** to categorize customer return comments.")
    nlp_pipeline = load_nlp_pipeline()
    if nlp_pipeline:
        known_classes = nlp_pipeline.classes_
        st.header("1. Model Categories")
        st.markdown(f"**Trained Categories:** {', '.join(known_classes)}")
        st.header("2. Test Live Input")
        reason_input = st.text_area(
            "Enter Customer Return Comment:",
            "The shoe was defective and the size guide was completely wrong.",
            height=100
        )
        if st.button("Classify Reason", type="primary"):
            if reason_input:
                with st.spinner("Processing text and classifying..."):
                    time.sleep(0.5)
                    clean_input = preprocess_text(reason_input)
                    predicted_category = nlp_pipeline.predict([clean_input])[0]
                    probabilities = nlp_pipeline.predict_proba([clean_input])[0]
                    confidence = max(probabilities) * 100
                st.success("Analysis Complete!")
                st.subheader(f"Predicted Operational Category:")
                st.markdown(f"### <span style='color: #FF5722;'>{predicted_category.upper()}</span>", unsafe_allow_html=True)
                st.markdown(f"Confidence Score: **{confidence:.2f}%**")
                df_proba = pd.DataFrame({'Category': known_classes, 'Probability': probabilities}).sort_values('Probability', ascending=False)
                fig, ax = plt.subplots(figsize=(8, 5))
                sns.barplot(x='Probability', y='Category', data=df_proba, palette='viridis')
                ax.set_title("Probability Distribution Across Categories")
                st.pyplot(fig)

def page_dynamic_return_analysis():
    st.title("🔬 Dynamic Return Analysis (Objective 2 - DB)")
    st.markdown("---")
    df_returns = load_and_prepare_return_data()
    if df_returns is not None:
        category_list = ["Overall"] + sorted(df_returns['product_category'].unique().tolist())
        selected_category = st.selectbox("Select Product Category:", options=category_list, index=0)
        chart_type = st.radio("Select Analysis Type:", ["Return Reasons", "Return vs Non-Return %"])
        st.markdown("---")
        if chart_type == "Return Reasons":
            plot_reason_pie_chart(df_returns, selected_category)
        else:
            plot_return_vs_nonreturn(df_returns, selected_category)
        st.caption(f"Total records analyzed: {df_returns.shape[0]}")

# ====================================================================
#                      MAIN STREAMLIT APP
# ====================================================================
st.set_page_config(layout="wide", page_title="ML E-commerce Dashboard")
st.sidebar.title("ML Operations Dashboard")
st.sidebar.markdown("Select an analysis tool below:")

page = st.sidebar.radio(
    "Choose Application:",
    (
        "Return Risk Predictor (Objective 1)",
        "Return Reason Classifier (Objective 2 - NLP)",
        "Dynamic Return Analysis (Objective 2 - DB)"
    )
)

st.sidebar.markdown("---")
st.sidebar.info(
    "This dashboard integrates XGBoost, NLP classification, and dynamic database-driven return analysis."
)

if page == "Return Risk Predictor (Objective 1)":
    page_return_predictor()
elif page == "Return Reason Classifier (Objective 2 - NLP)":
    page_reason_classifier()
elif page == "Dynamic Return Analysis (Objective 2 - DB)":
    page_dynamic_return_analysis()
