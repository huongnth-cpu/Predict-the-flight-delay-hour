"""
Streamlit Dashboard for NYCFlights13 Flight Delay Analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import logging
from pathlib import Path
import sys
sys.path.append('.')
from src.aviation.flight_operations import AviationDataProcessor, FlightDelayAnalyzer

# Configure page
st.set_page_config(
    page_title="NYCFlights13 Flight Delay Analysis",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .analysis-card {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border-left: 4px solid #28a745;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .success-message {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #c3e6cb;
    }
    .warning-message {
        background-color: #fff3cd;
        color: #856404;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #ffeaa7;
    }
</style>
""", unsafe_allow_html=True)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@st.cache_data
def load_model():
    """Load the trained model"""
    try:
        model_path = 'models/best_flight_delay_model.pkl'
        if Path(model_path).exists():
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            return model, None
        else:
            return None, "Model file not found"
    except Exception as e:
        return None, f"Error loading model: {str(e)}"

@st.cache_data
def load_preprocessor():
    """Load the preprocessor"""
    try:
        preprocessor_path = 'models/preprocessing.pkl'
        if Path(preprocessor_path).exists():
            with open(preprocessor_path, 'rb') as f:
                preprocessor = pickle.load(f)
            return preprocessor, None
        else:
            return None, "Preprocessor file not found"
    except Exception as e:
        return None, f"Error loading preprocessor: {str(e)}"

@st.cache_data
def load_sample_data():
    """Load sample data for visualization"""
    try:
        data_path = 'nycflights.csv'
        if Path(data_path).exists():
            df = pd.read_csv(data_path)
            return df, None
        else:
            # Create sample data
            np.random.seed(42)
            n_samples = 1000
            data = {
                'carrier': np.random.choice(['AA', 'UA', 'DL', 'WN'], n_samples),
                'origin': np.random.choice(['JFK', 'LGA', 'EWR'], n_samples),
                'dest': np.random.choice(['LAX', 'SFO', 'ORD', 'DFW'], n_samples),
                'hour': np.random.randint(0, 24, n_samples),
                'month': np.random.randint(1, 13, n_samples),
                'day': np.random.randint(1, 32, n_samples),
                'distance': np.random.randint(100, 3000, n_samples),
                'dep_delay': np.random.normal(0, 15, n_samples),
                'arr_delay': np.random.normal(0, 15, n_samples)
            }
            df = pd.DataFrame(data)
            df['delay_15min'] = (df['arr_delay'] >= 15).astype(int)
            return df, None
    except Exception as e:
        return None, f"Error loading data: {str(e)}"

def predict_delay(features, model, preprocessor):
    """Make delay prediction"""
    try:
        # Prepare features
        feature_array = np.array(features).reshape(1, -1)
        
        # Make prediction
        prediction = model.predict(feature_array)[0]
        probability = model.predict_proba(feature_array)[0]
        
        return prediction, probability
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return None, None

def main():
    """Main dashboard function"""
    
    # Header
    st.markdown('<h1 class="main-header">✈️ NYCFlights13 Flight Delay Analysis</h1>', 
                unsafe_allow_html=True)
    
    # Load data and models
    model, model_error = load_model()
    preprocessor, preprocessor_error = load_preprocessor()
    data, data_error = load_sample_data()
    
    # Sidebar
    st.sidebar.title("🎛️ Control Panel")
    
    # Check if models are loaded
    if model_error or preprocessor_error:
        st.sidebar.error("⚠️ Models not loaded properly")
        st.sidebar.write("Please ensure the models are trained first.")
        if model_error:
            st.sidebar.write(f"Model error: {model_error}")
        if preprocessor_error:
            st.sidebar.write(f"Preprocessor error: {preprocessor_error}")
    else:
        st.sidebar.success("✅ Models loaded successfully")
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Delay Analysis", "📈 Trends & Patterns", "🏢 Carrier Performance", "ℹ️ About"])
    
    with tab1:
        st.header("Flight Delay Analysis")
        
        if model and preprocessor:
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Flight Details")
                
                # Input form
                carrier = st.selectbox("Carrier", ['AA', 'UA', 'DL', 'WN', 'B6', 'EV', 'F9', 'FL', 'MQ', 'US', 'VX', 'YV'])
                origin = st.selectbox("Origin Airport", ['JFK', 'LGA', 'EWR'])
                dest = st.selectbox("Destination Airport", ['LAX', 'SFO', 'ORD', 'DFW', 'ATL', 'DEN', 'LAS', 'PHX', 'SEA', 'MIA'])
                hour = st.slider("Departure Hour", 0, 23, 12)
                month = st.slider("Month", 1, 12, 6)
                day = st.slider("Day", 1, 31, 15)
                distance = st.number_input("Distance (miles)", min_value=100, max_value=5000, value=1000)
                
                # Predict button
                if st.button("🔮 Predict Delay", type="primary"):
                    # Encode categorical features
                    features = []
                    for feature_name in preprocessor['feature_columns']:
                        if feature_name == 'carrier':
                            features.append(carrier)
                        elif feature_name == 'origin':
                            features.append(origin)
                        elif feature_name == 'dest':
                            features.append(dest)
                        elif feature_name == 'hour':
                            features.append(hour)
                        elif feature_name == 'month':
                            features.append(month)
                        elif feature_name == 'day':
                            features.append(day)
                        elif feature_name == 'distance':
                            features.append(distance)
                    
                    # Make prediction
                    prediction, probability = predict_delay(features, model, preprocessor)
                    
                    if prediction is not None:
                        col2.subheader("Prediction Result")
                        
                        if prediction == 1:
                            st.markdown('<div class="warning-message">', unsafe_allow_html=True)
                            st.write("⚠️ **Flight Delay Predicted**")
                            st.write(f"Probability: {probability[1]:.2%}")
                            st.markdown('</div>', unsafe_allow_html=True)
                        else:
                            st.markdown('<div class="success-message">', unsafe_allow_html=True)
                            st.write("✅ **Flight On Time**")
                            st.write(f"Probability: {probability[0]:.2%}")
                            st.markdown('</div>', unsafe_allow_html=True)
                        
                        # Probability bar
                        fig = go.Figure(go.Bar(
                            x=['On Time', 'Delayed'],
                            y=[probability[0], probability[1]],
                            marker_color=['green', 'red']
                        ))
                        fig.update_layout(
                            title="Delay Probability",
                            yaxis_title="Probability",
                            height=300
                        )
                        st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("⚠️ Please train the models first to use the prediction feature.")
    
    with tab2:
        st.header("Data Analysis")
        
        if data is not None:
            # Data overview
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Flights", len(data))
            with col2:
                delay_rate = data['delay_15min'].mean()
                st.metric("Delay Rate", f"{delay_rate:.1%}")
            with col3:
                avg_delay = data['arr_delay'].mean()
                st.metric("Avg Delay (min)", f"{avg_delay:.1f}")
            with col4:
                st.metric("Airports", len(data['origin'].unique()))
            
            # Visualizations
            col1, col2 = st.columns(2)
            
            with col1:
                # Delay by hour
                delay_by_hour = data.groupby('hour')['delay_15min'].mean()
                fig = px.line(x=delay_by_hour.index, y=delay_by_hour.values,
                             title="Delay Rate by Hour",
                             labels={'x': 'Hour', 'y': 'Delay Rate'})
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Delay by carrier
                delay_by_carrier = data.groupby('carrier')['delay_15min'].mean().sort_values(ascending=False)
                fig = px.bar(x=delay_by_carrier.index, y=delay_by_carrier.values,
                            title="Delay Rate by Carrier",
                            labels={'x': 'Carrier', 'y': 'Delay Rate'})
                st.plotly_chart(fig, use_container_width=True)
            
            # Data table
            st.subheader("Sample Data")
            st.dataframe(data.head(100), use_container_width=True)
        else:
            st.error(f"Error loading data: {data_error}")
    
    with tab3:
        st.header("Model Performance")
        
        # Load evaluation results if available
        try:
            results_path = 'outputs/reports/model_evaluation_results.json'
            if Path(results_path).exists():
                import json
                with open(results_path, 'r') as f:
                    results = json.load(f)
                
                # Display best model
                best_model = results['best_model']
                st.subheader(f"Best Model: {best_model['name']}")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Accuracy", f"{best_model['metrics']['accuracy']:.3f}")
                with col2:
                    st.metric("Precision", f"{best_model['metrics']['precision']:.3f}")
                with col3:
                    st.metric("Recall", f"{best_model['metrics']['recall']:.3f}")
                with col4:
                    st.metric("F1-Score", f"{best_model['metrics']['f1_score']:.3f}")
                
                # Model comparison
                st.subheader("Model Comparison")
                comparison_data = []
                for model_name, metrics in results['all_models'].items():
                    comparison_data.append({
                        'Model': model_name,
                        'Accuracy': metrics['accuracy'],
                        'F1-Score': metrics['f1_score'],
                        'AUC': metrics['auc_score']
                    })
                
                comparison_df = pd.DataFrame(comparison_data)
                st.dataframe(comparison_df, use_container_width=True)
            else:
                st.info("Model evaluation results not found. Please run the evaluation pipeline first.")
        except Exception as e:
            st.error(f"Error loading model performance data: {e}")
    
    with tab4:
        st.header("About This Project")
        
        st.markdown("""
        ## 🎯 Project Overview
        
        This dashboard provides flight delay prediction using machine learning models trained on the NYCFlights13 dataset.
        
        ## 📊 Features
        
        - **Real-time Prediction**: Predict flight delays based on flight details
        - **Data Analysis**: Interactive visualizations of flight data
        - **Model Performance**: Comprehensive model evaluation metrics
        - **SHAP Explanations**: Model interpretability and feature importance
        
        ## 🛠️ Technical Stack
        
        - **Frontend**: Streamlit
        - **ML Framework**: Scikit-learn
        - **Visualization**: Plotly, Matplotlib, Seaborn
        - **Model Explanation**: SHAP
        
        ## 📈 Model Performance
        
        The models are evaluated using multiple metrics:
        - Accuracy
        - Precision
        - Recall
        - F1-Score
        - AUC-ROC
        
        ## 🚀 Getting Started
        
        1. Train the models using the training pipeline
        2. Evaluate model performance
        3. Use the prediction interface to predict flight delays
        
        ## 📞 Contact
        
        - **Author**: huongnth-cpu
        - **Email**: huongnth@vaa.edu.vn
        - **Repository**: https://github.com/huongnth-cpu/Predict-the-flight-delay-hour
        """)

if __name__ == "__main__":
    main()
