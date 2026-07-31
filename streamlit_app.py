import streamlit as st
import pandas as pd
import joblib

# --- 1. Load Model Components ---#
@st.cache_resource
def load_model_components():
    # Make sure 'trek_recommendation_model.pkl' is in the same directory
    loaded_model_data = joblib.load('trek_recommendation_model.pkl')
    model = loaded_model_data['model']
    preprocessor = loaded_model_data['preprocessor']
    feature_names = loaded_model_data['feature_names']
    return model, preprocessor, feature_names

model, preprocessor, feature_names = load_model_components()

# --- 2. Load Original Dataset for Trek Lookup ---#
@st.cache_data
def load_original_df():
    # Make sure 'trek_recommendation_dataset.csv' is in the same directory
    df_original = pd.read_csv('trek_recommendation_dataset.csv')
    return df_original

df_original = load_original_df()

# --- 3. Build Trek Lookup Table ---#
@st.cache_data
def build_trek_lookup(df_original_data):
    trek_lookup = df_original_data.drop_duplicates(subset='trek_name').set_index('trek_name')[
        ['region', 'trek_distance_km', 'max_altitude_m', 'duration_days', 'difficulty_level']
    ].to_dict('index')
    return trek_lookup

trek_lookup = build_trek_lookup(df_original.copy())

# --- 4. Prediction Function (from notebook) ---#
def predict_recommendation(trek_user_data):
    input_df = pd.DataFrame([trek_user_data])
    preprocessed_input = preprocessor.transform(input_df)
    prediction = model.predict(preprocessed_input)
    recommendation = 'Yes' if prediction[0] == 1 else 'No'
    return recommendation

def predict_by_trek_name(trek_name: str, user_input: dict):
    if trek_name not in trek_lookup:
        st.error(f"'{trek_name}' not found in trek database")
        return None

    trek_details = trek_lookup[trek_name]
    full_input = {**trek_details, **user_input}  # merge trek info + user info
    return predict_recommendation(full_input)

# --- 5. Streamlit App Interface ---#
st.set_page_config(page_title="Trek Recommendation App", layout="centered")

st.title("🏔️ Trek Recommendation System")
st.write("Enter your details and select a trek to get a recommendation!")

# Get unique values for categorical inputs from df_original
regions = df_original['region'].unique().tolist()
seasons = df_original['season'].unique().tolist()
health_conditions = ['Poor', 'Average', 'Good'] # Defined ordinal order
fitness_levels = ['Low', 'Medium', 'High'] # Defined ordinal order
weather_forecasts = df_original['weather_forecast'].dropna().unique().tolist()
guide_options = ['Yes', 'No']

# Trek Selection
st.header("1. Select a Trek")
trek_names = list(trek_lookup.keys())
selected_trek_name = st.selectbox("Choose a Trek", trek_names)

if selected_trek_name:
    st.write(f"**Trek details for {selected_trek_name}:**")
    trek_info = trek_lookup[selected_trek_name]
    st.json(trek_info)

# User Input
st.header("2. Enter Your Personal Details")

with st.expander("Click to expand personal details input"): # Using expander to keep things tidy
    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age", min_value=8, max_value=80, value=30, step=1)
        bmi = st.slider("BMI", min_value=15.0, max_value=35.0, value=22.5, step=0.1)
        resting_heart_rate = st.slider("Resting Heart Rate", min_value=50, max_value=100, value=70, step=1)
        prior_experience_years = st.slider("Prior Trekking Experience (Years)", min_value=0.0, max_value=10.0, value=2.0, step=0.1)
        group_size = st.slider("Group Size", min_value=1, max_value=15, value=5, step=1)
        budget_inr = st.slider("Budget (INR)", min_value=3000.0, max_value=40000.0, value=15000.0, step=100.0)

    with col2:
        season_preference = st.selectbox("Preferred Season for You", seasons)
        health_condition = st.selectbox("Health Condition", health_conditions)
        fitness_level = st.selectbox("Fitness Level", fitness_levels)
        weather_forecast = st.selectbox("Expected Weather Forecast", weather_forecasts)
        guide_hired = st.selectbox("Hired a Guide?", guide_options)

user_input = {
    'age': age,
    'bmi': bmi,
    'health_condition': health_condition,
    'fitness_level': fitness_level,
    'resting_heart_rate': resting_heart_rate,
    'prior_experience_years': prior_experience_years,
    'group_size': group_size,
    'season': season_preference, # User's season preference
    'weather_forecast': weather_forecast,
    'guide_hired': guide_hired,
    'budget_inr': budget_inr
}

# Prediction Button
st.header("3. Get Your Recommendation")
if st.button("Get Recommendation"):
    if selected_trek_name:
        with st.spinner('Making a prediction...'):
            recommendation = predict_by_trek_name(selected_trek_name, user_input)
            if recommendation is not None:
                st.success(f"**Recommendation: {recommendation}**")
                if recommendation == 'Yes':
                    st.balloons()
                else:
                    st.warning("Consider reviewing your details or choosing a different trek.")
    else:
        st.error("Please select a trek first.")

st.markdown("---")
st.write("This app uses a machine learning model to recommend treks based on trek details and personal user data.")