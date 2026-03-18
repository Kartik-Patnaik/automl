import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import warnings
import requests
import json
import openai
import time
import hashlib
import pickle
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, VotingClassifier, VotingRegressor, IsolationForest
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC, SVR, OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.covariance import EllipticEnvelope
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, r2_score, mean_absolute_error, mean_absolute_percentage_error
)
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
import shap
from datetime import datetime
import uuid

# Optional imports
try:
    from xgboost import XGBClassifier, XGBRegressor
    xgb_available = True
except ImportError:
    xgb_available = False

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    lgbm_available = True
except ImportError:
    lgbm_available = False

try:
    from imblearn.over_sampling import RandomOverSampler, SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    imblearn_available = True
except ImportError:
    imblearn_available = False

try:
    from pyspark.sql import SparkSession
    spark_available = True
except ImportError:
    spark_available = False

warnings.filterwarnings('ignore')

# -------------------------------------------------------------------
st.set_page_config(page_title="AutoML with LLM & Advanced Models", layout="wide")
st.title("🤖 AutoML Assistant – Complete ML Pipeline with Experiment Tracking")

# -------------------------------------------------------------------
# Initialize session state with all required keys
if 'step' not in st.session_state:
    st.session_state.step = 1
if 'train_df' not in st.session_state:
    st.session_state.train_df = None
if 'train_df_original' not in st.session_state:
    st.session_state.train_df_original = None
if 'test_df' not in st.session_state:
    st.session_state.test_df = None
if 'target' not in st.session_state:
    st.session_state.target = None
if 'primary_key' not in st.session_state:
    st.session_state.primary_key = None
if 'datetime_col' not in st.session_state:
    st.session_state.datetime_col = None
if 'problem_type' not in st.session_state:
    st.session_state.problem_type = None
if 'meta_df' not in st.session_state:
    st.session_state.meta_df = None
if 'llm_provider' not in st.session_state:
    st.session_state.llm_provider = "None"
if 'use_pyspark' not in st.session_state:
    st.session_state.use_pyspark = False
if 'spark' not in st.session_state:
    st.session_state.spark = None
if 'ollama_model' not in st.session_state:
    st.session_state.ollama_model = 'llama3.2:3b'
if 'ollama_url' not in st.session_state:
    st.session_state.ollama_url = 'http://localhost:11434'
if 'grok_api_key' not in st.session_state:
    st.session_state.grok_api_key = ''
if 'grok_base_url' not in st.session_state:
    st.session_state.grok_base_url = 'https://api.x.ai/v1'
if 'use_gpu' not in st.session_state:
    st.session_state.use_gpu = False
if 'results' not in st.session_state:
    st.session_state.results = None
if 'trained_models' not in st.session_state:
    st.session_state.trained_models = None
if 'ensemble' not in st.session_state:
    st.session_state.ensemble = None
if 'X_train' not in st.session_state:
    st.session_state.X_train = None
if 'X_val' not in st.session_state:
    st.session_state.X_val = None
if 'y_train' not in st.session_state:
    st.session_state.y_train = None
if 'y_val' not in st.session_state:
    st.session_state.y_val = None
if 'X_train_scaled' not in st.session_state:
    st.session_state.X_train_scaled = None
if 'X_val_scaled' not in st.session_state:
    st.session_state.X_val_scaled = None
if 'feature_names' not in st.session_state:
    st.session_state.feature_names = None
if 'approach' not in st.session_state:
    st.session_state.approach = None
if 'exog_cols' not in st.session_state:
    st.session_state.exog_cols = None
if 'llm_features_applied' not in st.session_state:
    st.session_state.llm_features_applied = False
if 'llm_suggestions' not in st.session_state:
    st.session_state.llm_suggestions = None
if 'experiments' not in st.session_state:
    st.session_state.experiments = {}
if 'current_experiment_id' not in st.session_state:
    st.session_state.current_experiment_id = None
if 'cache_cleared' not in st.session_state:
    st.session_state.cache_cleared = False
if 'feature_explanations' not in st.session_state:
    st.session_state.feature_explanations = {}
if 'selected_features' not in st.session_state:
    st.session_state.selected_features = None
if 'best_ensemble' not in st.session_state:
    st.session_state.best_ensemble = None
if 'best_ensemble_combo' not in st.session_state:
    st.session_state.best_ensemble_combo = None
if 'best_ensemble_score' not in st.session_state:
    st.session_state.best_ensemble_score = None
if 'best_ensemble_threshold' not in st.session_state:
    st.session_state.best_ensemble_threshold = None
if 'predictions' not in st.session_state:
    st.session_state.predictions = None
if 'probabilities' not in st.session_state:
    st.session_state.probabilities = None
if 'best_thresholds' not in st.session_state:
    st.session_state.best_thresholds = None
if 'temp_problem_type' not in st.session_state:
    st.session_state.temp_problem_type = None
if 'llm_cache' not in st.session_state:
    st.session_state.llm_cache = {}
if 'manual_features' not in st.session_state:
    st.session_state.manual_features = []
if 'all_generated_features' not in st.session_state:
    st.session_state.all_generated_features = set()

# -------------------------------------------------------------------
# Cache management functions
def get_cache_key(prompt):
    """Generate a cache key from prompt"""
    return hashlib.md5(prompt.encode()).hexdigest()

def clear_llm_cache():
    """Clear the LLM cache"""
    st.session_state.llm_cache = {}
    st.session_state.cache_cleared = True
    st.success("✅ LLM cache cleared successfully!")

# -------------------------------------------------------------------
# Experiment management functions
def create_new_experiment():
    """Create a new experiment"""
    experiment_id = str(uuid.uuid4())[:8]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    st.session_state.experiments[experiment_id] = {
        'id': experiment_id,
        'timestamp': timestamp,
        'name': f"Experiment_{timestamp}",
        'results': None,
        'models': None,
        'ensemble': None,
        'features': None,
        'target': st.session_state.target,
        'problem_type': st.session_state.problem_type
    }
    st.session_state.current_experiment_id = experiment_id
    return experiment_id

def save_current_experiment():
    """Save current results to experiment"""
    if st.session_state.current_experiment_id and st.session_state.results:
        exp = st.session_state.experiments[st.session_state.current_experiment_id]
        exp['results'] = st.session_state.results
        exp['models'] = list(st.session_state.trained_models.keys()) if st.session_state.trained_models else []
        exp['ensemble'] = st.session_state.best_ensemble_score if st.session_state.best_ensemble_score else None
        exp['features'] = st.session_state.selected_features

def load_experiment(experiment_id):
    """Load an experiment"""
    if experiment_id in st.session_state.experiments:
        exp = st.session_state.experiments[experiment_id]
        st.session_state.results = exp['results']
        st.session_state.current_experiment_id = experiment_id
        st.success(f"✅ Loaded experiment: {exp['name']}")
        st.rerun()

# -------------------------------------------------------------------
# Sidebar configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    st.markdown(f"**Current Step:** {st.session_state.step}/6")

    # Cache management
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Clear Cache", key="clear_cache"):
            clear_llm_cache()
    with col2:
        if st.button("🔄 New Experiment", key="new_exp"):
            create_new_experiment()
            st.success("✅ New experiment created!")
            st.rerun()

    # Experiment selector
    if st.session_state.experiments:
        st.markdown("---")
        st.subheader("📊 Experiments")
        exp_options = {exp_id: f"{exp['name']} - {exp['problem_type']}" 
                      for exp_id, exp in st.session_state.experiments.items()}
        selected_exp = st.selectbox(
            "Load experiment:",
            options=list(exp_options.keys()),
            format_func=lambda x: exp_options[x],
            key="exp_selector"
        )
        if st.button("Load Selected", key="load_exp"):
            load_experiment(selected_exp)

    st.markdown("---")
    
    # LLM Provider selection
    llm_provider = st.radio(
        "Select LLM Provider",
        ["None", "OpenAI", "Ollama (Local)", "Grok (xAI)"],
        index=["None", "OpenAI", "Ollama (Local)", "Grok (xAI)"].index(st.session_state.llm_provider),
        key="sidebar_llm_provider"
    )
    st.session_state.llm_provider = llm_provider

    if llm_provider == "OpenAI":
        api_key = st.text_input("OpenAI API Key", type="password", key="openai_key")
        if api_key:
            openai.api_key = api_key
    elif llm_provider == "Ollama (Local)":
        st.session_state.ollama_model = st.text_input("Ollama Model", value=st.session_state.ollama_model, key="ollama_model_input")
        st.session_state.ollama_url = st.text_input("Ollama URL", value=st.session_state.ollama_url, key="ollama_url_input")
    elif llm_provider == "Grok (xAI)":
        st.session_state.grok_api_key = st.text_input("Grok API Key", type="password", key="grok_key")
        st.session_state.grok_base_url = st.text_input("Grok Base URL", value=st.session_state.grok_base_url, key="grok_url")

    # GPU option
    st.session_state.use_gpu = st.checkbox("Use GPU if available (CatBoost)", value=st.session_state.use_gpu, key="gpu_checkbox")

    # PySpark toggle
    if spark_available:
        st.session_state.use_pyspark = st.checkbox("Enable PySpark for large datasets (>50 MB)", 
                                                   value=st.session_state.use_pyspark, key="pyspark_checkbox")
    else:
        st.warning("PySpark not installed. Install with: pip install pyspark")
        st.session_state.use_pyspark = False

# -------------------------------------------------------------------
# Helper: Call LLM with caching
def call_llm(prompt, use_cache=True):
    provider = st.session_state.llm_provider
    if provider == "None":
        return None
    
    # Check cache first
    cache_key = get_cache_key(prompt)
    if use_cache and cache_key in st.session_state.llm_cache:
        st.info("📦 Using cached response")
        return st.session_state.llm_cache[cache_key]
    
    try:
        start_time = time.time()
        
        if provider == "OpenAI":
            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=500
            )
            result = response.choices[0].message.content
        elif provider == "Ollama (Local)":
            url = f"{st.session_state.ollama_url}/api/generate"
            payload = {
                "model": st.session_state.ollama_model,
                "prompt": prompt,
                "stream": False
            }
            resp = requests.post(url, json=payload)
            resp.raise_for_status()
            result = resp.json()["response"]
        elif provider == "Grok (xAI)":
            openai.api_base = st.session_state.grok_base_url
            openai.api_key = st.session_state.grok_api_key
            response = openai.ChatCompletion.create(
                model="grok-1",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=500
            )
            result = response.choices[0].message.content
        else:
            return None
        
        # Cache the result
        elapsed = time.time() - start_time
        st.info(f"⏱️ LLM call took {elapsed:.2f} seconds")
        
        if use_cache:
            st.session_state.llm_cache[cache_key] = result
        
        return result
    except Exception as e:
        st.error(f"LLM call failed: {e}")
        return None

# -------------------------------------------------------------------
# Helper: Load CSV
def load_data(uploaded_file, is_test=False):
    if not st.session_state.use_pyspark:
        return pd.read_csv(uploaded_file)

    uploaded_file.seek(0, 2)
    size_mb = uploaded_file.tell() / (1024 * 1024)
    uploaded_file.seek(0)

    if size_mb > 50:
        if st.session_state.spark is None:
            st.session_state.spark = SparkSession.builder.appName("AutoML").getOrCreate()
        spark_df = st.session_state.spark.read.csv(uploaded_file.name, header=True, inferSchema=True)
        if is_test:
            st.session_state.test_spark_df = spark_df
        else:
            st.session_state.train_spark_df = spark_df
        return spark_df.limit(1000).toPandas()
    else:
        return pd.read_csv(uploaded_file)

# -------------------------------------------------------------------
# STEP 1: Data upload
if st.session_state.step == 1:
    st.header("Step 1: Upload Data")
    
    col1, col2 = st.columns(2)
    with col1:
        train_file = st.file_uploader("Upload Training Data (CSV)", type=['csv'], key="train_upload")
        if train_file:
            df = load_data(train_file, is_test=False)
            st.session_state.train_df = df
            st.session_state.train_df_original = df.copy()
            st.success(f"Training data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
            st.dataframe(df.head())
    
    with col2:
        test_file = st.file_uploader("Upload Test Data (CSV) for prediction – optional", type=['csv'], key="test_upload")
        if test_file:
            test_df = load_data(test_file, is_test=True)
            st.session_state.test_df = test_df
            st.success(f"Test data loaded: {test_df.shape[0]} rows")
            st.dataframe(test_df.head())

    if st.session_state.train_df is not None:
        if st.button("Next →", key="next1"):
            create_new_experiment()
            st.session_state.step = 2
            st.rerun()

# -------------------------------------------------------------------
# STEP 2: Column selection and problem type
elif st.session_state.step == 2:
    st.header("Step 2: Specify Columns and Problem Type")
    df = st.session_state.train_df
    
    col1, col2 = st.columns(2)
    with col1:
        pk_options = ['None'] + list(df.columns)
        primary_key = st.selectbox("Select Primary Key / ID Column (will be excluded)", 
                                  pk_options, 
                                  index=0 if st.session_state.primary_key is None else 
                                  pk_options.index(st.session_state.primary_key) if st.session_state.primary_key in pk_options else 0,
                                  key="pk_select")
        st.session_state.primary_key = None if primary_key == 'None' else primary_key

        target_options = ['None'] + [c for c in df.columns if c != st.session_state.primary_key]
        target = st.selectbox("Select Target Variable", 
                             target_options,
                             index=0 if st.session_state.target is None else
                             target_options.index(st.session_state.target) if st.session_state.target in target_options else 0,
                             key="target_select")
        st.session_state.target = None if target == 'None' else target

        problem_type = st.radio("Problem Type", 
                               ["Regression", "Classification", "Time Series", "Clustering", "Anomaly Detection"],
                               index=["Regression", "Classification", "Time Series", "Clustering", "Anomaly Detection"].index(
                                   st.session_state.problem_type) if st.session_state.problem_type in ["Regression", "Classification", "Time Series", "Clustering", "Anomaly Detection"] else 0,
                               key="problem_type_radio")
        st.session_state.temp_problem_type = problem_type

        if problem_type == "Time Series":
            datetime_options = [c for c in df.columns if c not in [st.session_state.primary_key, st.session_state.target]]
            if datetime_options:
                datetime_col = st.selectbox("Select Datetime Column", 
                                          datetime_options,
                                          index=0 if st.session_state.datetime_col is None else
                                          datetime_options.index(st.session_state.datetime_col) if st.session_state.datetime_col in datetime_options else 0,
                                          key="datetime_select")
                st.session_state.datetime_col = datetime_col
            else:
                st.error("No suitable datetime column found")
                st.session_state.datetime_col = None
        else:
            st.session_state.datetime_col = None

    with col2:
        st.subheader("Optional Metadata for LLM")
        meta_file = st.file_uploader("Upload Metadata Table (CSV) – optional", type=['csv'], key="meta_upload")
        if meta_file:
            st.session_state.meta_df = pd.read_csv(meta_file)
            st.success("Metadata loaded")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back", key="back2"):
            st.session_state.step = 1
            st.rerun()
    with col2:
        if st.button("Next →", key="next2"):
            st.session_state.problem_type = st.session_state.temp_problem_type
            if st.session_state.problem_type == "Time Series" and st.session_state.datetime_col is None:
                st.error("Please select a datetime column for time series analysis")
            else:
                if st.session_state.current_experiment_id:
                    exp = st.session_state.experiments[st.session_state.current_experiment_id]
                    exp['problem_type'] = st.session_state.problem_type
                    exp['target'] = st.session_state.target
                st.session_state.step = 3
                st.rerun()

# -------------------------------------------------------------------
# STEP 3: LLM Feature Engineering with Manual Feature Creation
elif st.session_state.step == 3:
    st.header("Step 3: Feature Engineering")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back", key="back3"):
            st.session_state.step = 2
            st.rerun()
    
    # Create tabs for different feature creation methods
    tab1, tab2, tab3 = st.tabs(["🤖 AI Feature Generation", "✏️ Manual Feature Creation", "📊 View All Features"])
    
    with tab1:
        if st.session_state.llm_provider == "None":
            st.info("No LLM provider selected. Please configure LLM in sidebar or use manual feature creation.")
        else:
            st.write(f"Using **{st.session_state.llm_provider}**")
            
            st.subheader("✨ Generate New Features with AI")
            
            if st.session_state.meta_df is not None:
                st.info("📚 Metadata available for feature engineering")
                with st.expander("View Metadata"):
                    st.dataframe(st.session_state.meta_df.head())
            
            col1, col2 = st.columns(2)
            with col1:
                use_cache = st.checkbox("Use cache (faster)", value=True, key="use_cache")
            with col2:
                if st.button("🗑️ Clear Cache", key="clear_cache_btn"):
                    clear_llm_cache()
            
            with st.expander("✏️ Customize Feature Engineering Prompt"):
                custom_prompt = st.text_area(
                    "Custom prompt (optional):",
                    value="Create 5-10 new features that would help predict the target. Use transformations like log, exponential, polynomial features, interactions, and cyclic features (sin/cos) where appropriate.",
                    height=100,
                    key="custom_prompt"
                )
            
            df = st.session_state.train_df
            target = st.session_state.target
            
            existing_cols = df.columns.tolist()
            numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
            
            correlation_info = "N/A"
            if target and target in numeric_cols:
                try:
                    corr_data = df[numeric_cols].corr()[target].sort_values(ascending=False)
                    correlation_info = corr_data.to_string()
                except:
                    correlation_info = "Could not calculate correlations (non-numeric data)"
            
            data_info = f"""
Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns
Target: {target if target else 'None'}

Numeric columns: {', '.join(numeric_cols[:10])}
Categorical columns: {', '.join(df.select_dtypes(include=['object']).columns[:10])}

Column statistics:
{df.describe().to_string()}

Missing values:
{df.isnull().sum().to_dict()}

Correlations with target (numeric only):
{correlation_info}

Sample data (first 3 rows):
{df.head(3).to_string()}
"""
            
            if st.session_state.meta_df is not None:
                data_info += f"\n\nMetadata available:\n{st.session_state.meta_df.head().to_string()}"
            
            prompt = f"""You are a senior principal data science expert. Create new features for prediction and explain why each feature is important.

RULES:
1. Use ONLY these existing column names: {', '.join(existing_cols[:20])}
2. Return code and explanation in this format:
   # Feature: feature_name
   # Importance: [explain why this feature helps prediction - what pattern it captures, relationship with target]
   # Business Value: [what business insight this feature provides]
   df['feature_name'] = [creation code]
   
3. Handle missing values with .fillna()
4. Make code robust - check for column existence
5. Ensure features are created in correct order if they have dependencies

Data info:
{data_info}
"""

            st.markdown("---")
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                generate_button = st.button(
                    "🔮 GENERATE FEATURES WITH AI", 
                    key="gen_features", 
                    type="primary",
                    use_container_width=True
                )
            
            if generate_button:
                with st.spinner("🤖 AI is thinking... This may take 30-60 seconds"):
                    response = call_llm(prompt, use_cache=use_cache)
                    if response:
                        lines = response.split('\n')
                        code_lines = []
                        explanations = {}
                        business_values = {}
                        
                        current_feature = None
                        for line in lines:
                            if line.startswith('# Feature:'):
                                current_feature = line.replace('# Feature:', '').strip()
                            elif line.startswith('# Importance:') and current_feature:
                                explanations[current_feature] = line.replace('# Importance:', '').strip()
                            elif line.startswith('# Business Value:') and current_feature:
                                business_values[current_feature] = line.replace('# Business Value:', '').strip()
                            elif '=' in line and 'df[' in line and not line.strip().startswith('#'):
                                code_lines.append(line)
                        
                        st.session_state.llm_suggestions = '\n'.join(code_lines)
                        st.session_state.feature_explanations.update(explanations)
                        st.session_state.business_values = business_values
                        st.rerun()
            
            if st.session_state.llm_suggestions:
                st.subheader("📝 Suggested Features")
                
                if st.session_state.feature_explanations:
                    st.write("**✨ Why these features matter:**")
                    
                    for feature, explanation in st.session_state.feature_explanations.items():
                        with st.expander(f"📊 {feature}", expanded=True):
                            st.markdown(f"**Importance:** {explanation}")
                            if hasattr(st.session_state, 'business_values') and feature in st.session_state.business_values:
                                st.markdown(f"**Business Value:** {st.session_state.business_values[feature]}")
                
                st.code(st.session_state.llm_suggestions, language='python')
                
                def try_fix_feature(code_line, df, max_attempts=2):
                    original_line = code_line
                    fixes_tried = []
                    
                    for attempt in range(max_attempts):
                        try:
                            test_df = df.copy()
                            exec(code_line)
                            return True, code_line, []
                        except Exception as e:
                            error_msg = str(e)
                            fixes_tried.append(f"Attempt {attempt+1}: {error_msg}")
                            
                            if "name" in error_msg and "is not defined" in error_msg:
                                import re
                                missing_cols = re.findall(r"'([^']+)'", error_msg)
                                for missing in missing_cols:
                                    similar = [c for c in df.columns if missing.lower() in c.lower() or c.lower() in missing.lower()]
                                    if similar:
                                        code_line = code_line.replace(f"['{missing}']", f"['{similar[0]}']")
                                        code_line = code_line.replace(f".{missing}", f".{similar[0]}")
                            
                            elif "divide by zero" in error_msg.lower():
                                if '/' in code_line:
                                    parts = code_line.split('=')
                                    if len(parts) == 2:
                                        var_name = parts[0].strip()
                                        calculation = parts[1].strip()
                                        code_line = f"{var_name} = {calculation}.replace([np.inf, -np.inf], 0).fillna(0)"
                            
                            elif "unclosed" in error_msg.lower():
                                code_line = code_line.replace("'", '"')
                            
                            elif "cannot convert" in error_msg.lower():
                                if 'df[' in code_line:
                                    code_line = code_line.replace('=', '= pd.to_numeric(') + ', errors="coerce")'
                    
                    return False, original_line, fixes_tried
                
                working_features = []
                failed_features = []
                
                for line in st.session_state.llm_suggestions.split('\n'):
                    if '=' in line and 'df[' in line:
                        success, fixed_line, fixes = try_fix_feature(line, st.session_state.train_df)
                        if success:
                            working_features.append(fixed_line)
                        else:
                            failed_features.append((line, fixes))
                
                if working_features:
                    st.success(f"✅ {len(working_features)} features are working")
                    with st.expander("View working features"):
                        for f in working_features:
                            st.code(f)
                
                if failed_features:
                    st.error(f"❌ {len(failed_features)} features could not be fixed")
                    for line, fixes in failed_features:
                        with st.expander(f"Failed: {line[:50]}..."):
                            st.write("Fix attempts:")
                            for f in fixes:
                                st.write(f"  • {f}")
                            st.warning("This feature will be skipped")
                
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("✅ Apply Working Features", key="apply_features", type="primary"):
                        df_new = st.session_state.train_df.copy()
                        successful_lines = []
                        
                        for line in working_features:
                            try:
                                exec(line)
                                successful_lines.append(line)
                                # Extract feature name
                                if 'df[' in line:
                                    feature_name = line.split('df[')[1].split(']')[0].strip("'\"")
                                    st.session_state.all_generated_features.add(feature_name)
                            except Exception as e:
                                st.warning(f"Skipped a feature: {str(e)[:100]}")
                        
                        if successful_lines:
                            st.session_state.train_df = df_new
                            st.session_state.llm_features_applied = True
                            if 'llm_suggestions_history' not in st.session_state:
                                st.session_state.llm_suggestions_history = []
                            st.session_state.llm_suggestions_history.extend(successful_lines)
                            st.session_state.llm_suggestions = '\n'.join(successful_lines)
                            st.success(f"✅ Applied {len(successful_lines)} features")
                            st.rerun()
                
                with col2:
                    if st.button("🔄 Try Again", key="try_again"):
                        st.session_state.llm_suggestions = None
                        st.rerun()
    
    with tab2:
        st.subheader("✏️ Manual Feature Creation")
        
        st.write("Add custom features one by one. Each feature will be tested before adding.")
        
        # Display existing manual features
        if st.session_state.manual_features:
            st.write("**Current manual features:**")
            for i, feat in enumerate(st.session_state.manual_features):
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.code(feat['code'], language='python')
                    if feat['status'] == 'working':
                        st.success(f"✅ {feat['name']} - Working")
                    else:
                        st.error(f"❌ {feat['name']} - Failed: {feat['error']}")
                with col2:
                    if st.button("Remove", key=f"remove_feat_{i}"):
                        st.session_state.manual_features.pop(i)
                        st.rerun()
        
        # Add new feature
        st.write("---")
        st.write("**Add new feature:**")
        
        new_feature_name = st.text_input("Feature name:", key="new_feat_name")
        new_feature_code = st.text_area(
            "Feature code (use 'df' as the dataframe):",
            value="df['new_feature'] = df['existing_column'] * 2",
            height=100,
            key="new_feat_code"
        )
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🧪 Test Feature", key="test_feature"):
                try:
                    test_df = st.session_state.train_df.copy()
                    exec(new_feature_code)
                    st.success("✅ Feature code is valid!")
                    
                    # Show preview
                    if 'df[' in new_feature_code:
                        feature_name = new_feature_code.split('df[')[1].split(']')[0].strip("'\"")
                        if feature_name in test_df.columns:
                            st.write(f"Preview of '{feature_name}':")
                            st.write(test_df[feature_name].head())
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
        
        with col2:
            if st.button("➕ Add Feature", key="add_feature"):
                try:
                    test_df = st.session_state.train_df.copy()
                    exec(new_feature_code)
                    
                    # Extract feature name
                    if 'df[' in new_feature_code:
                        feature_name = new_feature_code.split('df[')[1].split(']')[0].strip("'\"")
                    else:
                        feature_name = new_feature_name if new_feature_name else f"feature_{len(st.session_state.manual_features)}"
                    
                    # Add to manual features
                    st.session_state.manual_features.append({
                        'name': feature_name,
                        'code': new_feature_code,
                        'status': 'working',
                        'error': None
                    })
                    
                    # Apply to actual dataframe
                    exec(new_feature_code)
                    st.session_state.train_df = test_df
                    st.session_state.all_generated_features.add(feature_name)
                    
                    st.success(f"✅ Added feature: {feature_name}")
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
                    st.session_state.manual_features.append({
                        'name': new_feature_name if new_feature_name else "unknown",
                        'code': new_feature_code,
                        'status': 'failed',
                        'error': str(e)
                    })
    
    with tab3:
        st.subheader("📊 All Generated Features")
        
        original_cols = set(st.session_state.train_df_original.columns)
        current_cols = set(st.session_state.train_df.columns)
        all_new_cols = current_cols - original_cols
        
        if all_new_cols:
            st.success(f"✅ Total new features created: {len(all_new_cols)}")
            
            for col in sorted(all_new_cols):
                with st.expander(f"📊 {col}"):
                    st.write("**Sample values:**")
                    st.write(st.session_state.train_df[col].head())
                    
                    st.write("**Statistics:**")
                    if st.session_state.train_df[col].dtype in ['int64', 'float64']:
                        st.write(st.session_state.train_df[col].describe())
                    
                    if col in st.session_state.feature_explanations:
                        st.info(f"💡 {st.session_state.feature_explanations[col]}")
        else:
            st.info("No new features created yet")
    
    # Feature selection for modeling
    st.markdown("---")
    st.subheader("🔍 Select Features for Modeling")
    all_features = st.session_state.train_df.columns.tolist()
    default_features = [f for f in all_features if f not in [st.session_state.target, st.session_state.primary_key]]
    
    selected_features = st.multiselect(
        "Choose features to keep for modeling:",
        options=all_features,
        default=default_features,
        key="feature_select_final"
    )
    
    if selected_features:
        st.session_state.selected_features = selected_features
    
    # Navigation
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("📊 Continue to EDA", key="continue_to_eda", type="primary"):
            if st.session_state.current_experiment_id:
                exp = st.session_state.experiments[st.session_state.current_experiment_id]
                exp['features'] = list(all_new_cols) if all_new_cols else []
            st.session_state.step = 4
            st.rerun()
    with col2:
        if st.button("↩️ Reset to Original", key="reset_all_features"):
            st.session_state.train_df = st.session_state.train_df_original.copy()
            st.session_state.llm_features_applied = False
            st.session_state.llm_suggestions = None
            st.session_state.feature_explanations = {}
            st.session_state.manual_features = []
            st.session_state.all_generated_features = set()
            st.rerun()
    with col3:
        if st.button("⏭️ Skip to EDA", key="skip_llm"):
            st.session_state.step = 4
            st.rerun()

# -------------------------------------------------------------------
# STEP 4: Exploratory Data Analysis with LLM Insights
elif st.session_state.step == 4:
    st.header("Step 4: Exploratory Data Analysis")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back", key="back4"):
            st.session_state.step = 3
            st.rerun()
    
    df = st.session_state.train_df
    target = st.session_state.target
    problem_type = st.session_state.problem_type
    dt_col = st.session_state.datetime_col
    
    # Show original vs new features
    original_cols = set(st.session_state.train_df_original.columns)
    current_cols = set(df.columns)
    new_cols = current_cols - original_cols
    
    if new_cols:
        st.success(f"✅ Dataset includes {len(new_cols)} new features")
        with st.expander("View new features with explanations"):
            for col in new_cols:
                st.write(f"**{col}**")
                if col in st.session_state.feature_explanations:
                    st.info(f"💡 {st.session_state.feature_explanations[col]}")
                st.dataframe(df[col].describe())
    
    # LLM-powered EDA Insights
    if st.session_state.llm_provider != "None":
        st.subheader("🔍 AI-Powered Data Insights")
        
        if st.button("Generate Deep Data Insights", key="gen_eda_insights"):
            with st.spinner("🤖 Analyzing your data... This may take 20-30 seconds"):
                
                # Prepare data summary safely - FIX: Handle non-numeric columns for correlations
                numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
                
                # Basic stats
                data_summary = f"""
DATASET OVERVIEW:
- Rows: {df.shape[0]:,}
- Columns: {df.shape[1]}
- New features created: {len(new_cols)}

COLUMN TYPES:
- Numeric columns: {len(numeric_cols)}
- Categorical columns: {len(df.select_dtypes(include=['object', 'category']).columns)}
- Datetime columns: {len(df.select_dtypes(include=['datetime64']).columns)}

TARGET VARIABLE:
- Name: {target if target else 'None'}
- Type: {df[target].dtype if target and target in df.columns else 'N/A'}

"""
                
                # Add target distribution for classification
                if target and target in df.columns and problem_type == 'Classification':
                    class_dist = df[target].value_counts().to_dict()
                    data_summary += f"\nCLASS DISTRIBUTION:\n{class_dist}\n"
                
                # Add correlation info safely
                if target and target in numeric_cols and len(numeric_cols) > 1:
                    try:
                        corr_with_target = df[numeric_cols].corr()[target].drop(target).sort_values(ascending=False)
                        top_correlations = corr_with_target.head(5).to_dict()
                        data_summary += f"\nTOP CORRELATIONS WITH TARGET:\n{top_correlations}\n"
                    except:
                        data_summary += "\nTOP CORRELATIONS: Unable to calculate (non-numeric data)\n"
                
                # Add missing values
                missing_vals = df.isnull().sum().to_dict()
                missing_percent = {k: round(v/len(df)*100, 2) for k, v in missing_vals.items() if v > 0}
                if missing_percent:
                    data_summary += f"\nMISSING VALUES (%):\n{missing_percent}\n"
                
                # Add basic stats for numeric columns
                if numeric_cols:
                    data_summary += f"\nNUMERIC COLUMN STATS:\n{df[numeric_cols].describe().to_string()}\n"
                
                # Add sample of categorical columns
                cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()[:3]
                if cat_cols:
                    data_summary += f"\nCATEGORICAL COLUMN SAMPLES:\n"
                    for col in cat_cols:
                        unique_vals = df[col].nunique()
                        top_vals = df[col].value_counts().head(3).to_dict()
                        data_summary += f"- {col}: {unique_vals} unique values, top: {top_vals}\n"

                prompt = f"""You are a senior principal data scientist and the company is betting on your right prediction. Analyze this dataset and provide:

1. KEY INSIGHTS (3-5 bullet points about important patterns, relationships, or anomalies)
2. POTENTIAL ISSUES (data quality problems, class imbalance, missing data concerns)
3. FEATURE RECOMMENDATIONS (which features seem most important and why)
4. MODELING STRATEGY (what approaches might work best for {problem_type})

DATA SUMMARY:
{data_summary}

NEW FEATURES CREATED:
{list(new_cols) if new_cols else 'None'}

PROBLEM TYPE: {problem_type}
TARGET: {target if target else 'None (unsupervised)'}

Provide a comprehensive but concise analysis in clear sections."""
                
                insights = call_llm(prompt)
                if insights:
                    st.markdown("### 📊 AI-Generated Data Insights")
                    st.markdown(insights)
    
    # Basic info
    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", f"{df.shape[0]:,}")
    col2.metric("Columns", df.shape[1])
    col3.metric("New Features", len(new_cols))
    
    # Data types with better formatting
    st.write("**📋 Data Types & Missing Values**")
    dtype_info = []
    for col in df.columns:
        col_type = str(df[col].dtype)
        missing_pct = (df[col].isnull().sum() / len(df)) * 100
        is_new = '✅' if col in new_cols else ''
        
        # Add sample values for context
        if df[col].dtype == 'object':
            sample_vals = df[col].dropna().unique()[:3].tolist()
            sample_str = f"Sample: {sample_vals}"
        else:
            sample_str = f"Range: {df[col].min():.2f} - {df[col].max():.2f}" if pd.api.types.is_numeric_dtype(df[col]) else ''
        
        dtype_info.append({
            'Column': col,
            'Type': col_type,
            'Missing %': f"{missing_pct:.1f}%",
            'New': is_new,
            'Info': sample_str[:50] + '...' if len(sample_str) > 50 else sample_str
        })
    
    dtype_df = pd.DataFrame(dtype_info)
    st.dataframe(dtype_df, use_container_width=True)
    
    # Summary statistics - separate numeric and categorical
    tab1, tab2 = st.tabs(["📊 Numeric Statistics", "📋 Categorical Statistics"])
    
    with tab1:
        numeric_df = df.select_dtypes(include=np.number)
        if not numeric_df.empty:
            st.dataframe(numeric_df.describe(), use_container_width=True)
        else:
            st.info("No numeric columns found")
    
    with tab2:
        cat_df = df.select_dtypes(include=['object', 'category'])
        if not cat_df.empty:
            cat_stats = []
            for col in cat_df.columns:
                cat_stats.append({
                    'Column': col,
                    'Unique Values': cat_df[col].nunique(),
                    'Most Common': cat_df[col].mode()[0] if not cat_df[col].mode().empty else 'N/A',
                    'Frequency': cat_df[col].value_counts().iloc[0] if not cat_df[col].value_counts().empty else 0,
                    'Missing': cat_df[col].isnull().sum()
                })
            st.dataframe(pd.DataFrame(cat_stats), use_container_width=True)
        else:
            st.info("No categorical columns found")
    
    # Interactive plots
    st.subheader("📈 Interactive Visualizations")
    
    # Let user choose columns to plot - only numeric for histograms
    plot_cols = st.multiselect(
        "Select columns to visualize:", 
        df.select_dtypes(include=np.number).columns.tolist(),
        default=df.select_dtypes(include=np.number).columns[:3].tolist() if len(df.select_dtypes(include=np.number).columns) > 0 else [],
        key="plot_cols"
    )
    
    if plot_cols:
        for col in plot_cols:
            fig = px.histogram(df, x=col, title=f'Distribution of {col}', marginal="box")
            if col in new_cols:
                fig.update_layout(title_font_color='green')
            st.plotly_chart(fig, use_container_width=True)
    
    # Correlation heatmap - only for numeric columns
    if st.checkbox("Show correlation heatmap", key="show_corr"):
        numeric_df = df.select_dtypes(include=np.number)
        if len(numeric_df.columns) > 1:
            corr = numeric_df.corr()
            fig = px.imshow(corr, text_auto=True, aspect="auto", title="Correlation Matrix (Numeric Columns Only)")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Need at least 2 numeric columns for correlation heatmap")
    
    # Target analysis
    if target and target in df.columns:
        st.subheader(f"🎯 Target Variable: {target}")
        
        if problem_type == 'Regression':
            fig = px.histogram(df, x=target, title='Target Distribution', marginal="box")
            st.plotly_chart(fig, use_container_width=True)
            
            # Show correlation with other numeric features
            numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
            if target in numeric_cols and len(numeric_cols) > 1:
                corr_with_target = df[numeric_cols].corr()[target].drop(target).sort_values(ascending=False)
                fig = px.bar(
                    x=corr_with_target.index,
                    y=corr_with_target.values,
                    title=f'Feature Correlations with {target}',
                    labels={'x': 'Feature', 'y': 'Correlation'}
                )
                st.plotly_chart(fig, use_container_width=True)
        
        elif problem_type == 'Classification':
            vc = df[target].value_counts().reset_index()
            vc.columns = [target, 'count']
            fig = px.bar(vc, x=target, y='count', title='Target Class Distribution')
            st.plotly_chart(fig, use_container_width=True)
    
    # Time series plot
    if problem_type == "Time Series" and dt_col and dt_col in df.columns:
        st.subheader("📅 Time Series Plot")
        try:
            df[dt_col] = pd.to_datetime(df[dt_col])
            df_sorted = df.sort_values(dt_col)
            fig = px.line(df_sorted, x=dt_col, y=target, title=f'{target} over time')
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Could not plot time series: {e}")
    
    # Download current data
    st.subheader("📥 Download Current Dataset")
    csv = df.to_csv(index=False)
    st.download_button(
        label="Download as CSV",
        data=csv,
        file_name="current_dataset.csv",
        mime="text/csv"
    )
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back to Feature Engineering", key="back_to_feat"):
            st.session_state.step = 3
            st.rerun()
    with col2:
        if st.button("Next → Model Training", key="next4"):
            st.session_state.step = 5
            st.rerun()
# -------------------------------------------------------------------
# -------------------------------------------------------------------
# STEP 5: Model Training and Evaluation (Complete fixed version)
elif st.session_state.step == 5:
    st.header("Step 5: Model Training and Evaluation")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back", key="back5"):
            st.session_state.step = 4
            st.rerun()
    
    df = st.session_state.train_df
    target = st.session_state.target
    pk = st.session_state.primary_key
    problem_type = st.session_state.problem_type
    
    # Feature selection
    st.subheader("🔍 Feature Selection")
    available_features = [col for col in df.columns if col not in [target, pk]]
    
    saved_features = st.session_state.get('selected_features')
    if saved_features is None:
        default_features = available_features
    else:
        default_features = [f for f in saved_features if f in available_features]
        if not default_features:
            default_features = available_features
    
    default_display = default_features[:10] if len(default_features) > 10 else default_features
    
    selected_features = st.multiselect(
        "Select features for modeling:",
        options=available_features,
        default=default_display,
        key="feature_select"
    )
    
    if not selected_features:
        st.warning("Please select at least one feature")
        st.stop()
    
    # Prepare data
    X = df[selected_features].copy()
    
    if target and target in df.columns:
        y = df[target].copy()
    else:
        y = None
        if problem_type not in ['Clustering', 'Anomaly Detection']:
            st.error(f"Target column '{target}' not found in data")
            st.stop()
    
    # Handle categorical columns
    cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    if cat_cols:
        st.info(f"📊 Categorical columns detected: {cat_cols}")
    
    # Train/validation split
    st.subheader("📊 Data Split")
    test_size = st.slider("Validation set size (%)", 10, 40, 20, key="test_size") / 100
    
    if y is not None:
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=test_size, random_state=42)
        st.success(f"Training set: {len(X_train)} rows | Validation set: {len(X_val)} rows")
    else:
        X_train, X_val = train_test_split(X, test_size=test_size, random_state=42)
        y_train, y_val = None, None
    
    # Handle missing values
    st.subheader("🛠️ Missing Value Handling")
    missing_method = st.radio(
        "Choose handling method:",
        ["Fill with median/mode", "Drop rows with missing"],
        horizontal=True,
        key="missing_method"
    )
    
    if missing_method == "Fill with median/mode":
        for col in X_train.columns:
            if col in X_train.select_dtypes(include=np.number).columns:
                median_val = X_train[col].median()
                X_train[col].fillna(median_val, inplace=True)
                if col in X_val.columns:
                    X_val[col].fillna(median_val, inplace=True)
            else:
                mode_val = X_train[col].mode()[0] if not X_train[col].mode().empty else 'missing'
                X_train[col].fillna(mode_val, inplace=True)
                if col in X_val.columns:
                    X_val[col].fillna(mode_val, inplace=True)
    else:
        train_mask = X_train.notnull().all(axis=1)
        X_train = X_train[train_mask]
        if y_train is not None:
            y_train = y_train[train_mask]
        
        if X_val is not None:
            val_mask = X_val.notnull().all(axis=1)
            X_val = X_val[val_mask]
            if y_val is not None:
                y_val = y_val[val_mask]
    
    # Encode categorical variables
    st.subheader("🔄 Encoding Categorical Variables")
    
    encoders = {}
    for col in cat_cols:
        if col in X_train.columns:
            le = LabelEncoder()
            X_train[col] = le.fit_transform(X_train[col].astype(str))
            encoders[col] = le
            
            if col in X_val.columns:
                X_val[col] = X_val[col].map(lambda s: le.transform([str(s)])[0] if str(s) in le.classes_ else -1)
            
            st.write(f"✅ Encoded {col}")
    
    # Class Imbalance Handling
    imbalance_method = "None"
    imbalance_applied = False
    
    if problem_type == 'Classification' and y_train is not None:
        st.subheader("⚖️ Class Imbalance Handling")
        
        class_dist = pd.Series(y_train).value_counts()
        st.write("**Class Distribution in Training Set:**")
        st.write(class_dist)
        
        if len(class_dist) > 1:
            minority_class = class_dist.idxmin()
            majority_class = class_dist.idxmax()
            imbalance_ratio = class_dist.max() / class_dist.min()
            
            if imbalance_ratio > 1.5:
                st.warning(f"⚠️ Class imbalance detected! Ratio: {imbalance_ratio:.2f}:1")
            
            imbalance_options = ["None", "Random Oversampling", "Random Undersampling"]
            if imblearn_available:
                imbalance_options.append("SMOTE")
            
            selected_method = st.radio(
                "Select handling method:",
                imbalance_options,
                horizontal=True,
                key="imbalance_method_radio"
            )
            
            X_train_original = X_train.copy()
            y_train_original = y_train.copy()
            
            if selected_method != "None":
                try:
                    if selected_method == "Random Oversampling":
                        from sklearn.utils import resample
                        df_train = pd.concat([pd.DataFrame(X_train), pd.Series(y_train, name='target')], axis=1)
                        
                        df_majority = df_train[df_train['target'] == majority_class]
                        df_minority = df_train[df_train['target'] == minority_class]
                        
                        df_minority_upsampled = resample(df_minority, 
                                                       replace=True, 
                                                       n_samples=len(df_majority), 
                                                       random_state=42)
                        
                        df_upsampled = pd.concat([df_majority, df_minority_upsampled])
                        X_train = df_upsampled.drop('target', axis=1)
                        y_train = df_upsampled['target']
                        st.success(f"✅ Applied Random Oversampling. New training size: {len(X_train)}")
                        imbalance_applied = True
                        
                    elif selected_method == "Random Undersampling":
                        from sklearn.utils import resample
                        df_train = pd.concat([pd.DataFrame(X_train), pd.Series(y_train, name='target')], axis=1)
                        
                        df_majority = df_train[df_train['target'] == majority_class]
                        df_minority = df_train[df_train['target'] == minority_class]
                        
                        df_majority_downsampled = resample(df_majority, 
                                                         replace=False, 
                                                         n_samples=len(df_minority), 
                                                         random_state=42)
                        
                        df_downsampled = pd.concat([df_majority_downsampled, df_minority])
                        X_train = df_downsampled.drop('target', axis=1)
                        y_train = df_downsampled['target']
                        st.success(f"✅ Applied Random Undersampling. New training size: {len(X_train)}")
                        imbalance_applied = True
                        
                    elif selected_method == "SMOTE" and imblearn_available:
                        from imblearn.over_sampling import SMOTE
                        smote = SMOTE(random_state=42)
                        X_train, y_train = smote.fit_resample(X_train, y_train)
                        st.success(f"✅ Applied SMOTE. New training size: {len(X_train)}")
                        imbalance_applied = True
                        
                except Exception as e:
                    st.error(f"Error applying {selected_method}: {str(e)}")
                    st.warning("Falling back to original data")
                    X_train = X_train_original
                    y_train = y_train_original
                    selected_method = "None"
            
            imbalance_method = selected_method
    
    # Scale features
    st.subheader("📏 Feature Scaling")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val) if X_val is not None else None
    
    # Store in session state
    st.session_state.X_train_scaled = X_train_scaled
    st.session_state.X_val_scaled = X_val_scaled
    st.session_state.X_train = X_train
    st.session_state.X_val = X_val
    st.session_state.y_train = y_train
    st.session_state.y_val = y_val
    st.session_state.feature_names = selected_features
    st.session_state.scaler = scaler
    
    # Model selection
    st.subheader("🤖 Select Base Models")
    
    do_tuning = st.checkbox("Perform Hyperparameter Tuning (slower but better results)", value=False, key="do_tuning")
    
    if problem_type == 'Regression':
        models = {
            'Linear Regression': LinearRegression(),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            'XGBoost': XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1) if xgb_available else None,
            'LightGBM': LGBMRegressor(n_estimators=100, random_state=42, n_jobs=-1, verbose=-1) if lgbm_available else None,
            'CatBoost': CatBoostRegressor(verbose=0, random_state=42),
            'SVM': SVR(kernel='rbf')
        }
        
        param_grids = {
            'Random Forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5, 10]
            },
            'XGBoost': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.3],
                'max_depth': [3, 5, 7]
            },
            'LightGBM': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.3],
                'num_leaves': [31, 50, 100]
            },
            'CatBoost': {
                'iterations': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.3],
                'depth': [3, 5, 7]
            }
        }
    else:  # Classification
        models = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
            'XGBoost': XGBClassifier(n_estimators=100, random_state=42, n_jobs=-1, eval_metric='logloss') if xgb_available else None,
            'LightGBM': LGBMClassifier(n_estimators=100, random_state=42, n_jobs=-1, verbose=-1) if lgbm_available else None,
            'CatBoost': CatBoostClassifier(verbose=0, random_state=42),
            'SVM': SVC(kernel='rbf', probability=True, random_state=42)
        }
        
        param_grids = {
            'Random Forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5, 10]
            },
            'XGBoost': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.3],
                'max_depth': [3, 5, 7]
            },
            'LightGBM': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.3],
                'num_leaves': [31, 50, 100]
            },
            'CatBoost': {
                'iterations': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.3],
                'depth': [3, 5, 7]
            },
            'Logistic Regression': {
                'C': [0.1, 1.0, 10.0],
                'penalty': ['l2']
            },
            'SVM': {
                'C': [0.1, 1.0, 10.0],
                'gamma': ['scale', 'auto'],
                'kernel': ['rbf']
            }
        }
    
    models = {name: model for name, model in models.items() if model is not None}
    
    selected_models = []
    cols = st.columns(3)
    for i, model_name in enumerate(models.keys()):
        with cols[i % 3]:
            if st.checkbox(model_name, value=True, key=f"model_select_{model_name}"):
                selected_models.append(model_name)
    
    if not selected_models:
        st.warning("Please select at least one model")
        st.stop()
    
    # Metric selection
    st.subheader("📏 Evaluation Metrics")
    
    if problem_type == 'Regression':
        metric_options = ['R² Score', 'MAE', 'MSE', 'RMSE', 'MAPE']
        optimize_metric = st.selectbox("Metric to optimize for ensemble:", metric_options, index=0, key="opt_metric")
    else:
        metric_options = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
        if len(np.unique(y_train)) == 2:
            metric_options.append('AUC-ROC')
        optimize_metric = st.selectbox("Metric to optimize for ensemble:", metric_options, index=3, key="opt_metric_class")
    
    selected_metrics = []
    cols = st.columns(4)
    for i, metric in enumerate(metric_options):
        with cols[i % 4]:
            if st.checkbox(metric, value=True, key=f"metric_select_{metric}"):
                selected_metrics.append(metric)
    
    def find_best_threshold(y_true, y_pred_proba, metric='F1 Score'):
        thresholds = np.arange(0.1, 0.9, 0.02)
        best_score = 0
        best_threshold = 0.5
        scores = []
        
        for threshold in thresholds:
            y_pred = (y_pred_proba >= threshold).astype(int)
            
            if metric == 'F1 Score':
                score = f1_score(y_true, y_pred, average='weighted', zero_division=0)
            elif metric == 'Precision':
                score = precision_score(y_true, y_pred, average='weighted', zero_division=0)
            elif metric == 'Recall':
                score = recall_score(y_true, y_pred, average='weighted', zero_division=0)
            elif metric == 'Accuracy':
                score = accuracy_score(y_true, y_pred)
            else:
                score = f1_score(y_true, y_pred, average='weighted', zero_division=0)
            
            scores.append(score)
            
            if score > best_score:
                best_score = score
                best_threshold = threshold
        
        return best_threshold, best_score, thresholds, scores
    
    if st.button("🚀 Train Base Models" + (" with Tuning" if do_tuning else ""), key="train_models", type="primary"):
        results = {}
        trained_models = {}
        predictions = {}
        probabilities = {}
        best_thresholds = {}
        best_params = {}
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for idx, model_name in enumerate(selected_models):
            status_text.text(f"Training {model_name}... ({idx+1}/{len(selected_models)})")
            
            try:
                model = models[model_name]
                
                if imbalance_method != "None" and hasattr(model, 'class_weight'):
                    if model_name in ['Random Forest', 'Logistic Regression']:
                        model.class_weight = 'balanced'
                
                if do_tuning and model_name in param_grids:
                    status_text.text(f"Tuning {model_name}...")
                    grid_search = GridSearchCV(
                        model, 
                        param_grids[model_name], 
                        cv=3, 
                        scoring='r2' if problem_type == 'Regression' else 'f1_weighted',
                        n_jobs=-1
                    )
                    grid_search.fit(X_train_scaled, y_train)
                    model = grid_search.best_estimator_
                    best_params[model_name] = grid_search.best_params_
                    st.info(f"✅ Best params for {model_name}: {grid_search.best_params_}")
                else:
                    model.fit(X_train_scaled, y_train)
                
                trained_models[model_name] = model
                
                if problem_type == 'Classification' and hasattr(model, 'predict_proba'):
                    y_pred_proba = model.predict_proba(X_val_scaled)
                    
                    if y_pred_proba.shape[1] == 2:
                        y_pred_proba = y_pred_proba[:, 1]
                        probabilities[model_name] = y_pred_proba
                        
                        y_pred = (y_pred_proba >= 0.5).astype(int)
                        
                        best_threshold, best_score, thresh, scores = find_best_threshold(
                            y_val, y_pred_proba, optimize_metric
                        )
                        best_thresholds[model_name] = {
                            'threshold': best_threshold,
                            'score': best_score,
                            'all_thresholds': thresh.tolist(),
                            'all_scores': scores
                        }
                        
                        y_pred_optimized = (y_pred_proba >= best_threshold).astype(int)
                        predictions[model_name] = y_pred_optimized
                    else:
                        y_pred = model.predict(X_val_scaled)
                        predictions[model_name] = y_pred
                        best_thresholds[model_name] = {'threshold': 'N/A (multi-class)'}
                else:
                    y_pred = model.predict(X_val_scaled)
                    predictions[model_name] = y_pred
                
                model_results = {}
                
                if problem_type == 'Regression':
                    if 'R² Score' in selected_metrics:
                        model_results['R² Score'] = round(r2_score(y_val, y_pred), 4)
                    if 'MAE' in selected_metrics:
                        model_results['MAE'] = round(mean_absolute_error(y_val, y_pred), 4)
                    if 'MSE' in selected_metrics:
                        model_results['MSE'] = round(mean_squared_error(y_val, y_pred), 4)
                    if 'RMSE' in selected_metrics:
                        model_results['RMSE'] = round(np.sqrt(mean_squared_error(y_val, y_pred)), 4)
                    if 'MAPE' in selected_metrics:
                        model_results['MAPE'] = round(mean_absolute_percentage_error(y_val, y_pred), 4)
                else:
                    y_pred_final = predictions[model_name]
                    
                    if 'Accuracy' in selected_metrics:
                        model_results['Accuracy'] = round(accuracy_score(y_val, y_pred_final), 4)
                    if 'Precision' in selected_metrics:
                        model_results['Precision'] = round(precision_score(y_val, y_pred_final, average='weighted', zero_division=0), 4)
                    if 'Recall' in selected_metrics:
                        model_results['Recall'] = round(recall_score(y_val, y_pred_final, average='weighted', zero_division=0), 4)
                    if 'F1 Score' in selected_metrics:
                        model_results['F1 Score'] = round(f1_score(y_val, y_pred_final, average='weighted', zero_division=0), 4)
                    
                    if isinstance(best_thresholds.get(model_name), dict) and 'threshold' in best_thresholds[model_name]:
                        if best_thresholds[model_name]['threshold'] != 'N/A (multi-class)':
                            model_results['Best Threshold'] = round(best_thresholds[model_name]['threshold'], 2)
                
                results[model_name] = model_results
                
            except Exception as e:
                st.error(f"Error training {model_name}: {str(e)}")
            
            progress_bar.progress((idx + 1) / len(selected_models))
        
        status_text.text("Training complete!")
        
        st.session_state.results = results
        st.session_state.trained_models = trained_models
        st.session_state.predictions = predictions
        st.session_state.probabilities = probabilities
        st.session_state.best_thresholds = best_thresholds
        st.session_state.best_params = best_params if do_tuning else None
        st.session_state.optimize_metric = optimize_metric
        
        save_current_experiment()
        
        st.success("✅ All base models trained!")
        st.rerun()
    
    if st.session_state.results:
        st.subheader("📊 Base Model Performance")
        
        results_df = pd.DataFrame(st.session_state.results).T
        
        styled_df = results_df.style.highlight_max(axis=0, color='lightgreen').highlight_min(axis=0, color='lightcoral')
        st.dataframe(styled_df, use_container_width=True)
        
        if st.session_state.best_params:
            with st.expander("🔧 Best Hyperparameters"):
                for model, params in st.session_state.best_params.items():
                    st.write(f"**{model}:** {params}")
        
        if problem_type == 'Classification' and st.session_state.best_thresholds:
            st.subheader("🎯 Threshold Optimization")
            
            for model_name, threshold_info in st.session_state.best_thresholds.items():
                if isinstance(threshold_info, dict) and 'all_thresholds' in threshold_info:
                    fig = px.line(
                        x=threshold_info['all_thresholds'],
                        y=threshold_info['all_scores'],
                        title=f'{model_name} - {st.session_state.optimize_metric} vs Threshold',
                        labels={'x': 'Threshold', 'y': st.session_state.optimize_metric}
                    )
                    fig.add_vline(x=threshold_info['threshold'], line_dash="dash", line_color="red")
                    fig.add_annotation(x=threshold_info['threshold'], y=threshold_info['score'],
                                     text=f"Best: {threshold_info['threshold']:.2f}",
                                     showarrow=True, arrowhead=1)
                    st.plotly_chart(fig, use_container_width=True)
        
        # ============================================
        # ENSEMBLE MODEL SECTION
        # ============================================
        st.subheader("🎯 Create Ensemble Model")
        
        ensemble_type = st.radio(
            "Select ensemble type:",
            ["Voting Ensemble (combine all models)", "Stacking Ensemble (meta-model)", "Find Best Combination"],
            horizontal=True,
            key="ensemble_type_selector"
        )
        
        if ensemble_type == "Voting Ensemble (combine all models)":
            st.write("Combine all selected models with weighted voting")
            
            available_models = list(st.session_state.trained_models.keys())
            
            if len(available_models) < 2:
                st.warning("Need at least 2 models to create ensemble")
            else:
                st.write("**Select models for ensemble:**")
                ensemble_models = []
                cols = st.columns(3)
                for i, model_name in enumerate(available_models):
                    with cols[i % 3]:
                        if st.checkbox(model_name, value=True, key=f"ensemble_select_{model_name}"):
                            ensemble_models.append(model_name)
                
                if ensemble_models:
                    st.write("**Set weights (optional):**")
                    weights = {}
                    cols = st.columns(len(ensemble_models))
                    for i, model_name in enumerate(ensemble_models):
                        with cols[i]:
                            weights[model_name] = st.number_input(
                                f"Weight for {model_name[:10]}", 
                                min_value=0.0, 
                                value=1.0, 
                                step=0.1,
                                key=f"weight_{model_name}"
                            )
                    
                    if st.button("Create Voting Ensemble", key="create_voting"):
                        weight_values = [weights[m] for m in ensemble_models]
                        total = sum(weight_values)
                        if total > 0:
                            norm_weights = [w/total for w in weight_values]
                            
                            estimators = [(name, st.session_state.trained_models[name]) for name in ensemble_models]
                            
                            if problem_type == 'Regression':
                                ensemble = VotingRegressor(estimators, weights=norm_weights)
                            else:
                                ensemble = VotingClassifier(estimators, voting='soft', weights=norm_weights)
                            
                            ensemble.fit(X_train_scaled, y_train)
                            
                            if problem_type == 'Classification' and hasattr(ensemble, 'predict_proba'):
                                ensemble_proba = ensemble.predict_proba(X_val_scaled)
                                if ensemble_proba.shape[1] == 2:
                                    ensemble_proba = ensemble_proba[:, 1]
                                    best_th, best_score, _, _ = find_best_threshold(y_val, ensemble_proba, optimize_metric)
                                    ensemble_pred = (ensemble_proba >= best_th).astype(int)
                                    st.info(f"🎯 Optimal threshold for ensemble: {best_th:.2f}")
                                else:
                                    ensemble_pred = ensemble.predict(X_val_scaled)
                            else:
                                ensemble_pred = ensemble.predict(X_val_scaled)
                            
                            ensemble_results = {}
                            if problem_type == 'Regression':
                                for metric in selected_metrics:
                                    if metric == 'R² Score':
                                        ensemble_results[metric] = round(r2_score(y_val, ensemble_pred), 4)
                                    elif metric == 'MAE':
                                        ensemble_results[metric] = round(mean_absolute_error(y_val, ensemble_pred), 4)
                                    elif metric == 'MSE':
                                        ensemble_results[metric] = round(mean_squared_error(y_val, ensemble_pred), 4)
                                    elif metric == 'RMSE':
                                        ensemble_results[metric] = round(np.sqrt(mean_squared_error(y_val, ensemble_pred)), 4)
                                    elif metric == 'MAPE':
                                        ensemble_results[metric] = round(mean_absolute_percentage_error(y_val, ensemble_pred), 4)
                            else:
                                if 'Accuracy' in selected_metrics:
                                    ensemble_results['Accuracy'] = round(accuracy_score(y_val, ensemble_pred), 4)
                                if 'Precision' in selected_metrics:
                                    ensemble_results['Precision'] = round(precision_score(y_val, ensemble_pred, average='weighted', zero_division=0), 4)
                                if 'Recall' in selected_metrics:
                                    ensemble_results['Recall'] = round(recall_score(y_val, ensemble_pred, average='weighted', zero_division=0), 4)
                                if 'F1 Score' in selected_metrics:
                                    ensemble_results['F1 Score'] = round(f1_score(y_val, ensemble_pred, average='weighted', zero_division=0), 4)
                            
                            st.success("✅ Voting Ensemble created!")
                            
                            comparison = results_df.copy()
                            ensemble_row = pd.DataFrame([ensemble_results])
                            comparison = pd.concat([comparison, ensemble_row], ignore_index=True)
                            comparison.index = list(results_df.index) + ['Voting Ensemble']
                            
                            st.write("**Ensemble Performance vs Base Models:**")
                            st.dataframe(comparison.style.highlight_max(axis=0, color='lightgreen'), use_container_width=True)
                            
                            st.session_state.ensemble = ensemble
                            st.session_state.ensemble_results = ensemble_results
                            st.session_state.predictions['Voting_Ensemble'] = ensemble_pred
                            
                            save_current_experiment()
                        else:
                            st.warning("Total weights must be > 0")
        
        elif ensemble_type == "Stacking Ensemble (meta-model)":
            st.write("Use a meta-model to learn from base model predictions")
            
            available_models = list(st.session_state.trained_models.keys())
            
            if len(available_models) < 2:
                st.warning("Need at least 2 models to create stacking ensemble")
            else:
                st.write("**Select base models for stacking:**")
                base_models = []
                cols = st.columns(3)
                for i, model_name in enumerate(available_models):
                    with cols[i % 3]:
                        if st.checkbox(model_name, value=True, key=f"stacking_base_{model_name}"):
                            base_models.append(model_name)
                
                if base_models:
                    st.write("**Select meta-model:**")
                    if problem_type == 'Regression':
                        meta_options = ['Linear Regression', 'Random Forest']
                        meta_choice = st.selectbox("Meta-model:", meta_options, key="meta_choice_reg")
                        
                        if meta_choice == 'Linear Regression':
                            meta_model = LinearRegression()
                        else:
                            meta_model = RandomForestRegressor(n_estimators=50, random_state=42)
                    else:
                        meta_options = ['Logistic Regression', 'Random Forest']
                        meta_choice = st.selectbox("Meta-model:", meta_options, key="meta_choice_clf")
                        
                        if meta_choice == 'Logistic Regression':
                            meta_model = LogisticRegression(max_iter=1000, random_state=42)
                        else:
                            meta_model = RandomForestClassifier(n_estimators=50, random_state=42)
                    
                    if st.button("Create Stacking Ensemble", key="create_stacking"):
                        from sklearn.ensemble import StackingRegressor, StackingClassifier
                        
                        estimators = [(name, st.session_state.trained_models[name]) for name in base_models]
                        
                        if problem_type == 'Regression':
                            ensemble = StackingRegressor(estimators=estimators, final_estimator=meta_model, cv=5)
                        else:
                            ensemble = StackingClassifier(estimators=estimators, final_estimator=meta_model, cv=5)
                        
                        ensemble.fit(X_train_scaled, y_train)
                        ensemble_pred = ensemble.predict(X_val_scaled)
                        
                        ensemble_results = {}
                        if problem_type == 'Regression':
                            for metric in selected_metrics:
                                if metric == 'R² Score':
                                    ensemble_results[metric] = round(r2_score(y_val, ensemble_pred), 4)
                                elif metric == 'MAE':
                                    ensemble_results[metric] = round(mean_absolute_error(y_val, ensemble_pred), 4)
                                elif metric == 'MSE':
                                    ensemble_results[metric] = round(mean_squared_error(y_val, ensemble_pred), 4)
                                elif metric == 'RMSE':
                                    ensemble_results[metric] = round(np.sqrt(mean_squared_error(y_val, ensemble_pred)), 4)
                                elif metric == 'MAPE':
                                    ensemble_results[metric] = round(mean_absolute_percentage_error(y_val, ensemble_pred), 4)
                        else:
                            if 'Accuracy' in selected_metrics:
                                ensemble_results['Accuracy'] = round(accuracy_score(y_val, ensemble_pred), 4)
                            if 'Precision' in selected_metrics:
                                ensemble_results['Precision'] = round(precision_score(y_val, ensemble_pred, average='weighted', zero_division=0), 4)
                            if 'Recall' in selected_metrics:
                                ensemble_results['Recall'] = round(recall_score(y_val, ensemble_pred, average='weighted', zero_division=0), 4)
                            if 'F1 Score' in selected_metrics:
                                ensemble_results['F1 Score'] = round(f1_score(y_val, ensemble_pred, average='weighted', zero_division=0), 4)
                        
                        st.success("✅ Stacking Ensemble created!")
                        
                        comparison = results_df.copy()
                        ensemble_row = pd.DataFrame([ensemble_results])
                        comparison = pd.concat([comparison, ensemble_row], ignore_index=True)
                        comparison.index = list(results_df.index) + ['Stacking Ensemble']
                        
                        st.write("**Ensemble Performance vs Base Models:**")
                        st.dataframe(comparison.style.highlight_max(axis=0, color='lightgreen'), use_container_width=True)
                        
                        st.session_state.ensemble = ensemble
                        st.session_state.ensemble_results = ensemble_results
                        st.session_state.predictions['Stacking_Ensemble'] = ensemble_pred
                        
                        save_current_experiment()
        
        else:  # Find Best Combination
            from itertools import combinations
            
            st.info("Testing all possible model combinations to find the best ensemble...")
            
            valid_models = list(st.session_state.trained_models.keys())
            
            if len(valid_models) < 2:
                st.warning("Need at least 2 models to find combinations")
            else:
                if st.button("🔍 Find Best Ensemble Combination", key="find_best_combo"):
                    all_combinations = []
                    
                    max_combo_size = min(len(valid_models), 4)
                    for r in range(2, max_combo_size + 1):
                        for combo in combinations(valid_models, r):
                            all_combinations.append(list(combo))
                    
                    if not all_combinations:
                        st.warning("No valid combinations to test")
                    else:
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        best_score = -np.inf
                        best_combo = None
                        best_threshold = 0.5
                        best_weights = None
                        combo_results = []
                        
                        for idx, combo in enumerate(all_combinations):
                            status_text.text(f"Testing combination {idx+1}/{len(all_combinations)}: {combo}")
                            
                            combo_preds = []
                            for model_name in combo:
                                if model_name in st.session_state.predictions:
                                    combo_preds.append(st.session_state.predictions[model_name])
                            
                            if not combo_preds:
                                continue
                            
                            combo_preds = np.array(combo_preds)
                            
                            n_models = len(combo)
                            equal_weights = np.ones(n_models) / n_models
                            
                            base_scores = []
                            for m in combo:
                                if problem_type == 'Regression':
                                    score = results_df.loc[m, 'R² Score'] if 'R² Score' in results_df.columns else 0
                                else:
                                    score = results_df.loc[m, 'F1 Score'] if 'F1 Score' in results_df.columns else 0
                                base_scores.append(max(0.1, score))
                            
                            perf_weights = np.array(base_scores) / sum(base_scores) if sum(base_scores) > 0 else equal_weights
                            
                            for weights, weight_type in [(equal_weights, "equal"), (perf_weights, "performance")]:
                                if problem_type == 'Regression':
                                    ensemble_pred = np.average(combo_preds, axis=0, weights=weights)
                                    score = r2_score(y_val, ensemble_pred)
                                else:
                                    ensemble_pred = []
                                    for i in range(combo_preds.shape[1]):
                                        votes = {}
                                        for j, pred in enumerate(combo_preds[:, i]):
                                            votes[pred] = votes.get(pred, 0) + weights[j]
                                        ensemble_pred.append(max(votes.items(), key=lambda x: x[1])[0])
                                    
                                    score = f1_score(y_val, ensemble_pred, average='weighted', zero_division=0)
                                    
                                    if all(m in st.session_state.probabilities for m in combo):
                                        ensemble_proba = np.zeros(len(y_val))
                                        for j, model_name in enumerate(combo):
                                            if model_name in st.session_state.probabilities:
                                                ensemble_proba += weights[j] * st.session_state.probabilities[model_name]
                                        
                                        best_th, best_th_score, _, _ = find_best_threshold(y_val, ensemble_proba, optimize_metric)
                                        
                                        if best_th_score > score:
                                            score = best_th_score
                                            best_threshold = best_th
                                            ensemble_pred = (ensemble_proba >= best_th).astype(int)
                                
                                combo_results.append({
                                    'combination': combo,
                                    'score': score,
                                    'weights': weights.tolist() if hasattr(weights, 'tolist') else weights,
                                    'weight_type': weight_type,
                                    'threshold': best_threshold if problem_type == 'Classification' else None
                                })
                                
                                if score > best_score:
                                    best_score = score
                                    best_combo = combo
                                    best_threshold = best_threshold
                                    best_weights = weights
                            
                            progress_bar.progress((idx + 1) / len(all_combinations))
                        
                        status_text.text("Combination search complete!")
                        
                        combo_results.sort(key=lambda x: x['score'], reverse=True)
                        
                        st.success(f"✅ Best combination found: {best_combo}")
                        st.write(f"**Best {optimize_metric} Score:** {best_score:.4f}")
                        if problem_type == 'Classification' and best_threshold != 0.5:
                            st.write(f"**Optimal Threshold:** {best_threshold:.2f}")
                        
                        st.subheader("🏆 Top 5 Ensemble Combinations")
                        
                        top_combos = combo_results[:5]
                        for i, combo in enumerate(top_combos):
                            with st.expander(f"#{i+1}: {combo['combination']} - Score: {combo['score']:.4f}"):
                                st.write(f"**Models:** {combo['combination']}")
                                st.write(f"**Weight type:** {combo['weight_type']}")
                                weight_dict = {combo['combination'][j]: float(combo['weights'][j]) for j in range(len(combo['combination']))}
                                st.write(f"**Weights:** {weight_dict}")
                                if combo['threshold'] and combo['threshold'] != 0.5:
                                    st.write(f"**Threshold:** {combo['threshold']:.2f}")
                        
                        best_estimators = [(name, st.session_state.trained_models[name]) for name in best_combo]
                        
                        if problem_type == 'Regression':
                            best_ensemble = VotingRegressor(best_estimators, weights=best_weights)
                        else:
                            best_ensemble = VotingClassifier(best_estimators, voting='soft', weights=best_weights)
                        
                        best_ensemble.fit(X_train_scaled, y_train)
                        
                        # Convert numpy arrays to Python floats for session state
                        st.session_state.best_ensemble = best_ensemble
                        st.session_state.best_ensemble_combo = best_combo
                        st.session_state.best_ensemble_score = float(best_score)
                        st.session_state.best_ensemble_weights = best_weights.tolist() if hasattr(best_weights, 'tolist') else best_weights
                        st.session_state.best_ensemble_threshold = float(best_threshold) if problem_type == 'Classification' and best_threshold != 0.5 else None
                        
                        if problem_type == 'Classification' and best_threshold != 0.5 and hasattr(best_ensemble, 'predict_proba'):
                            ensemble_proba = best_ensemble.predict_proba(X_val_scaled)
                            if ensemble_proba.shape[1] == 2:
                                ensemble_proba = ensemble_proba[:, 1]
                                ensemble_pred = (ensemble_proba >= best_threshold).astype(int)
                            else:
                                ensemble_pred = best_ensemble.predict(X_val_scaled)
                        else:
                            ensemble_pred = best_ensemble.predict(X_val_scaled)
                        
                        st.session_state.predictions['Best_Ensemble'] = ensemble_pred
                        
                        ensemble_results = {}
                        if problem_type == 'Regression':
                            ensemble_results['R² Score'] = round(r2_score(y_val, ensemble_pred), 4)
                            ensemble_results['MAE'] = round(mean_absolute_error(y_val, ensemble_pred), 4)
                        else:
                            ensemble_results['F1 Score'] = round(f1_score(y_val, ensemble_pred, average='weighted', zero_division=0), 4)
                            ensemble_results['Accuracy'] = round(accuracy_score(y_val, ensemble_pred), 4)
                        
                        comparison = results_df.copy()
                        ensemble_row = pd.DataFrame([ensemble_results])
                        comparison = pd.concat([comparison, ensemble_row], ignore_index=True)
                        comparison.index = list(results_df.index) + ['Best Ensemble']
                        
                        st.write("**Best Ensemble vs Base Models:**")
                        st.dataframe(comparison.style.highlight_max(axis=0, color='lightgreen'), use_container_width=True)
                        
                        save_current_experiment()
    
    # Navigation buttons - FIXED: Ensure step changes to 6
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back to EDA", key="back_to_eda"):
            st.session_state.step = 4
            st.rerun()
    with col2:
        if st.button("✅ Finish → Final Step", key="finish_step5", type="primary"):
            save_current_experiment()
            st.session_state.step = 6
            st.success("Moving to final step...")
            st.rerun()
# -------------------------------------------------------------------
# STEP 6: Final Output with fixed threshold display
elif st.session_state.step == 6:
    st.header("Step 6: Final Model and Comprehensive Analysis")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back to Training", key="back6"):
            st.session_state.step = 5
            st.rerun()
    
    st.balloons()
    st.success("🎉 Congratulations! Your model is ready!")
    
    # Create tabs for different views
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Summary", "📈 Performance", "🔍 Feature Analysis", "📥 Downloads"])
    
    with tab1:
        st.subheader("📋 Project Summary")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Problem Type", st.session_state.problem_type)
        with col2:
            st.metric("Target Variable", st.session_state.target)
        with col3:
            if st.session_state.X_train is not None:
                st.metric("Training Size", len(st.session_state.X_train))
        
        # Show all generated features
        if st.session_state.train_df_original is not None and st.session_state.train_df is not None:
            original_cols = set(st.session_state.train_df_original.columns)
            current_cols = set(st.session_state.train_df.columns)
            new_cols = current_cols - original_cols
            if new_cols:
                st.info(f"✅ {len(new_cols)} new features were created")
                with st.expander("View new features"):
                    for col in sorted(new_cols):
                        st.write(f"• {col}")
        
        # Best model info
        if st.session_state.results:
            results_df = pd.DataFrame(st.session_state.results).T
            
            st.subheader("🏆 Best Individual Model")
            if st.session_state.problem_type in ['Regression', 'Time Series']:
                if 'R² Score' in results_df.columns:
                    best_model = results_df['R² Score'].idxmax()
                    best_score = results_df.loc[best_model, 'R² Score']
                    st.success(f"**{best_model}** with R² Score: **{best_score}**")
            elif st.session_state.problem_type == 'Classification':
                if 'F1 Score' in results_df.columns:
                    best_model = results_df['F1 Score'].idxmax()
                    best_score = results_df.loc[best_model, 'F1 Score']
                    st.success(f"**{best_model}** with F1 Score: **{best_score}**")
        
        # Best ensemble info - FIXED: Properly check and display threshold
        if st.session_state.get('best_ensemble') is not None:
            st.subheader("🎯 Best Ensemble Model")
            if st.session_state.get('best_ensemble_combo'):
                st.success(f"**Combination:** {st.session_state.best_ensemble_combo}")
            if st.session_state.get('best_ensemble_score') is not None:
                st.write(f"**Score:** {st.session_state.best_ensemble_score:.4f}")
            
            # FIX: Check threshold properly
            best_threshold = st.session_state.get('best_ensemble_threshold')
            if best_threshold is not None and best_threshold != 0.5:
                st.write(f"**Optimal Threshold:** {best_threshold:.2f}")
            
            weights = st.session_state.get('best_ensemble_weights')
            if weights is not None and len(weights) > 0:
                st.write("**Weights:**")
                if st.session_state.best_ensemble_combo:
                    for model, weight in zip(st.session_state.best_ensemble_combo, weights):
                        st.write(f"- {model}: {float(weight):.3f}")
    
    with tab2:
        st.subheader("📊 Performance Comparison")
        
        if st.session_state.results:
            results_df = pd.DataFrame(st.session_state.results).T
            
            # Add ensemble if available
            if st.session_state.get('best_ensemble') is not None and st.session_state.get('best_ensemble_score') is not None:
                ensemble_row = {}
                for col in results_df.columns:
                    if col in ['R² Score', 'MAE', 'MSE', 'RMSE', 'MAPE', 'Accuracy', 'Precision', 'Recall', 'F1 Score']:
                        ensemble_row[col] = st.session_state.best_ensemble_score
                results_df.loc['Best Ensemble'] = ensemble_row
            
            # Show comparison chart
            numeric_cols = results_df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                metric_to_plot = st.selectbox("Select metric to visualize:", numeric_cols, key="final_metric")
                
                fig = px.bar(
                    results_df.reset_index(),
                    x='index',
                    y=metric_to_plot,
                    title=f'Model Comparison - {metric_to_plot}',
                    color=metric_to_plot,
                    color_continuous_scale='RdYlGn'
                )
                st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.subheader("🔍 Feature Importance Analysis")
        
        if st.session_state.feature_names and st.session_state.trained_models:
            importance_data = []
            
            for model_name, model in st.session_state.trained_models.items():
                if hasattr(model, 'feature_importances_'):
                    importances = model.feature_importances_
                    for feat, imp in zip(st.session_state.feature_names, importances):
                        importance_data.append({
                            'Model': model_name,
                            'Feature': feat,
                            'Importance': imp
                        })
            
            if importance_data:
                imp_df = pd.DataFrame(importance_data)
                fig = px.bar(imp_df, x='Feature', y='Importance', color='Model', 
                           title='Feature Importance Across Models',
                           barmode='group')
                st.plotly_chart(fig, use_container_width=True)
            
            # Show feature explanations
            if st.session_state.get('feature_explanations'):
                st.subheader("📝 Feature Explanations")
                for feature, explanation in st.session_state.feature_explanations.items():
                    if feature in st.session_state.feature_names:
                        with st.expander(f"✨ {feature}"):
                            st.write(explanation)
    
    with tab4:
        st.subheader("📥 Download Results")
        
        # Download performance metrics
        if st.session_state.results:
            results_df = pd.DataFrame(st.session_state.results).T
            csv = results_df.to_csv()
            st.download_button(
                label="Download Performance Metrics (CSV)",
                data=csv,
                file_name=f"performance_{st.session_state.current_experiment_id}.csv",
                mime="text/csv",
                key="download_perf"
            )
        
        # Download predictions
        if st.session_state.get('predictions') and st.session_state.X_val is not None:
            pred_df = pd.DataFrame()
            
            if st.session_state.primary_key and st.session_state.primary_key in st.session_state.train_df.columns:
                pred_df['ID'] = range(len(st.session_state.X_val))
            else:
                pred_df['ID'] = range(len(st.session_state.X_val))
            
            if st.session_state.y_val is not None:
                pred_df['Actual'] = st.session_state.y_val.values
            
            for name, preds in st.session_state.predictions.items():
                pred_df[f'{name}_Predicted'] = preds
            
            if st.session_state.get('best_ensemble') is not None:
                best_ensemble = st.session_state.best_ensemble
                ensemble_pred = best_ensemble.predict(st.session_state.X_val_scaled)
                pred_df['Best_Ensemble_Predicted'] = ensemble_pred
                
                # Add probability if available
                if st.session_state.problem_type == 'Classification' and hasattr(best_ensemble, 'predict_proba'):
                    ensemble_proba = best_ensemble.predict_proba(st.session_state.X_val_scaled)
                    if ensemble_proba.shape[1] == 2:
                        pred_df['Ensemble_Probability'] = ensemble_proba[:, 1]
            
            csv_pred = pred_df.to_csv(index=False)
            st.download_button(
                label="Download All Predictions (CSV)",
                data=csv_pred,
                file_name=f"predictions_{st.session_state.current_experiment_id}.csv",
                mime="text/csv",
                key="download_pred_final"
            )
    
    # Restart button
    st.markdown("---")
    if st.button("🔄 Start New Project", key="restart"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()