# app.py - Alternative version without plotly
import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.patches as mpatches

# Page configuration
st.set_page_config(
    page_title="Addiction Risk Assessment System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium look
st.markdown("""
<style>
    /* Main container styling */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Custom header */
    .premium-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        padding: 2rem;
        border-radius: 20px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        border: 1px solid rgba(255,255,255,0.1);
    }
    
    .premium-header h1 {
        color: white;
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .premium-header p {
        color: #a0a0a0;
        font-size: 1.1rem;
    }
    
    /* Card styling */
    .risk-card {
        background: white;
        border-radius: 20px;
        padding: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        margin-bottom: 1.5rem;
        transition: transform 0.3s;
    }
    
    .risk-card:hover {
        transform: translateY(-5px);
    }
    
    .risk-high {
        background: linear-gradient(135deg, #ff6b6b 0%, #c92a2a 100%);
        color: white;
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        animation: pulse 2s infinite;
    }
    
    .risk-moderate {
        background: linear-gradient(135deg, #ffd43b 0%, #e67700 100%);
        color: white;
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
    }
    
    .risk-low {
        background: linear-gradient(135deg, #51cf66 0%, #2b8a3e 100%);
        color: white;
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
    }
    
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.02); }
        100% { transform: scale(1); }
    }
    
    /* Info boxes */
    .info-box {
        background: rgba(255,255,255,0.95);
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        border-left: 5px solid #667eea;
        box-shadow: 0 5px 15px rgba(0,0,0,0.08);
    }
    
    .tip-box {
        background: linear-gradient(135deg, #f0f7ff 0%, #e6f0ff 100%);
        border-radius: 15px;
        padding: 1.2rem;
        margin: 1rem 0;
        border-right: 3px solid #667eea;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        font-size: 1.1rem;
        font-weight: 600;
        border-radius: 50px;
        transition: all 0.3s;
        width: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 20px rgba(102, 126, 234, 0.4);
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 2rem;
        margin-top: 3rem;
        background: rgba(0,0,0,0.05);
        border-radius: 20px;
        font-size: 0.9rem;
        color: #666;
    }
    
    /* Responsive design */
    @media (max-width: 768px) {
        .premium-header h1 {
            font-size: 1.5rem;
        }
    }
</style>
""", unsafe_allow_html=True)

# Load models
@st.cache_resource
def load_models():
    try:
        alcohol_model = joblib.load("alcohol_best_model.pkl")
        nicotine_model = joblib.load("nicotine_best_model.pkl")
        screen_model = joblib.load("screen_best_model.pkl")
        return alcohol_model, nicotine_model, screen_model
    except:
        st.error("❌ Models not found. Please run model_train.py first!")
        return None, None, None

alcohol_model, nicotine_model, screen_model = load_models()

# Header
st.markdown("""
<div class="premium-header">
    <h1 style="display: inline-block;">🧠 Addiction Risk Assessment System</h1>
    <p style="margin-top: 1rem;">Evidence-based risk assessment for substance and behavioral addictions.<br>
    <strong>Disclaimer:</strong> This tool is for educational purposes and should not replace professional medical advice.</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### 🎯 Assessment Menu")
    
    addiction_type = st.selectbox(
        "Select Addiction Type",
        ("🍺 Alcohol Use Disorder", "🚬 Nicotine Dependence", "📱 Screen/Internet Addiction"),
        format_func=lambda x: x.split(" ")[1] if " " in x else x
    )
    
    st.markdown("---")
    st.markdown("### 📊 Understanding Your Risk")
    st.info("""
    This assessment uses machine learning models trained on clinical data to evaluate risk levels.
    
    **Risk Levels:**
    - 🟢 **Low**: Minimal indicators
    - 🟡 **Moderate**: Some concerning patterns
    - 🔴 **High**: Significant risk factors present
    """)
    
    st.markdown("---")
    st.markdown("### 🆘 Need Immediate Help?")
    st.markdown("""
    **SAMHSA Helpline:** 1-800-662-4357  
    **Crisis Text Line:** Text HOME to 741741  
    **National Helpline:** 1-800-662-HELP
    """)

def create_risk_meter(probability):
    """Create a risk meter using matplotlib"""
    fig, ax = plt.subplots(figsize=(10, 2))
    
    # Create gradient bar
    colors = ['#51cf66', '#ffd43b', '#ff6b6b']
    cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list('risk', colors, N=100)
    
    # Create horizontal bar
    ax.barh(0, 100, color='lightgray', height=0.5)
    
    # Fill based on probability
    ax.barh(0, probability * 100, color=cmap(probability), height=0.5)
    
    # Add marker
    ax.plot(probability * 100, 0, 'v', markersize=15, color='darkblue', markeredgecolor='white', markeredgewidth=2)
    
    # Customize
    ax.set_xlim(0, 100)
    ax.set_ylim(-1, 1)
    ax.set_yticks([])
    ax.set_xlabel('Risk Level (%)', fontsize=12, fontweight='bold')
    
    # Add risk level labels
    ax.text(15, -0.5, 'Low', ha='center', fontsize=10, color='#2b8a3e', fontweight='bold')
    ax.text(50, -0.5, 'Moderate', ha='center', fontsize=10, color='#e67700', fontweight='bold')
    ax.text(85, -0.5, 'High', ha='center', fontsize=10, color='#c92a2a', fontweight='bold')
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    
    return fig

# Main content
if addiction_type == "🍺 Alcohol Use Disorder":
    st.markdown("## 🍺 Alcohol Use Disorder Risk Assessment")
    st.markdown("Based on **DSM-5 criteria** for Alcohol Use Disorder")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📝 Drinking Patterns")
        drinking_frequency = st.slider("Drinking frequency (days/week)", 0, 7, 2)
        drinks_per_occasion = st.slider("Drinks per typical occasion", 0, 20, 3)
        binge_episodes = st.slider("Binge episodes (past month)", 0, 20, 1)
        
        st.markdown("### ⚠️ Behavioral Indicators")
        cravings = st.slider("Craving intensity (1-10)", 1, 10, 3)
        failed_attempts = st.slider("Failed attempts to cut down (past year)", 0, 10, 0)
        neglected_responsibilities = st.selectbox("Neglected responsibilities due to drinking", ["No", "Yes"])
    
    with col2:
        st.markdown("### 🩺 Clinical Criteria")
        continued_use = st.selectbox("Continued use despite problems", ["No", "Yes"])
        tolerance = st.selectbox("Tolerance (need more for same effect)", ["No", "Yes"])
        withdrawal = st.selectbox("Withdrawal symptoms when stopping", ["No", "Yes"])
        time_spent = st.slider("Time spent on drinking-related activities (1-5)", 1, 5, 2)
        
        st.markdown("### 📋 Demographics")
        age = st.number_input("Age", 18, 100, 35)
        gender = st.selectbox("Gender", ["Female", "Male"])
        family_history = st.selectbox("Family history of alcohol problems", ["No", "Yes"])
    
    # Convert to numeric
    gender_num = 1 if gender == "Male" else 0
    family_history_num = 1 if family_history == "Yes" else 0
    neglected_responsibilities_num = 1 if neglected_responsibilities == "Yes" else 0
    continued_use_num = 1 if continued_use == "Yes" else 0
    tolerance_num = 1 if tolerance == "Yes" else 0
    withdrawal_num = 1 if withdrawal == "Yes" else 0
    
    # Create input dataframe
    input_data = pd.DataFrame([{
        'drinking_frequency': drinking_frequency,
        'drinks_per_occasion': drinks_per_occasion,
        'binge_episodes': binge_episodes,
        'cravings': cravings,
        'failed_attempts': failed_attempts,
        'neglected_responsibilities': neglected_responsibilities_num,
        'continued_use': continued_use_num,
        'tolerance': tolerance_num,
        'withdrawal': withdrawal_num,
        'time_spent': time_spent,
        'age': age,
        'gender': gender_num,
        'family_history': family_history_num
    }])
    
    if st.button("🔍 Assess Alcohol Risk", type="primary"):
        with st.spinner("Analyzing your responses..."):
            if alcohol_model:
                prediction = alcohol_model.predict(input_data)[0]
                proba = alcohol_model.predict_proba(input_data)[0][1]
                
                st.markdown("---")
                
                # Determine risk level
                if proba >= 0.7:
                    risk_level = "High"
                    risk_class = "risk-high"
                    icon = "⚠️"
                elif proba >= 0.4:
                    risk_level = "Moderate"
                    risk_class = "risk-moderate"
                    icon = "⚡"
                else:
                    risk_level = "Low"
                    risk_class = "risk-low"
                    icon = "✅"
                
                # Display risk result
                st.markdown(f"""
                <div class="{risk_class}">
                    <h2>{icon} {risk_level} Risk of Alcohol Use Disorder</h2>
                    <h3>Risk Probability: {proba:.1%}</h3>
                    <p>Based on DSM-5 criteria and machine learning analysis</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Display risk meter
                st.pyplot(create_risk_meter(proba))
                
                # Recommendations
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("""
                    <div class="tip-box">
                        <h4>📋 Understanding Your Risk</h4>
                        <p>This assessment is based on DSM-5 criteria for Alcohol Use Disorder:</p>
                        <ul>
                            <li><strong>Mild:</strong> 2-3 criteria present</li>
                            <li><strong>Moderate:</strong> 4-5 criteria present</li>
                            <li><strong>Severe:</strong> 6+ criteria present</li>
                        </ul>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown("""
                    <div class="tip-box">
                        <h4>🛠️ Recommended Actions</h4>
                        <ul>
                            <li>📞 Consult a healthcare provider</li>
                            <li>📱 Try drink-tracking apps</li>
                            <li>👥 Join support groups (AA, SMART Recovery)</li>
                            <li>🧘 Practice stress management techniques</li>
                            <li>🏃 Increase physical activity</li>
                        </ul>
                    </div>
                    """, unsafe_allow_html=True)

# Similar sections for Nicotine and Screen addiction (copy from previous version, but remove plotly references)

elif addiction_type == "🚬 Nicotine Dependence":
    st.markdown("## 🚬 Nicotine Dependence Risk Assessment")
    st.markdown("Based on the **Fagerström Test for Nicotine Dependence**")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Smoking Patterns")
        cigs_per_day = st.slider("Cigarettes per day", 0, 60, 10)
        time_to_first = st.selectbox("Time to first cigarette after waking", 
                                    ["≤5 min", "6-30 min", "31-60 min", ">60 min"])
        time_map = {"≤5 min": 5, "6-30 min": 15, "31-60 min": 30, ">60 min": 60}
        time_to_first_num = time_map[time_to_first]
        
        difficulty_refraining = st.slider("Difficulty refraining in no-smoking areas (1-5)", 1, 5, 2)
    
    with col2:
        st.markdown("### 🔄 Behavioral Patterns")
        hardest_cigarette = st.selectbox("Which cigarette is hardest to give up?",
                                        ["Morning", "Any", "Evening"])
        cigarette_map = {"Morning": 1, "Any": 2, "Evening": 3}
        hardest_cigarette_num = cigarette_map[hardest_cigarette]
        
        smoke_when_sick = st.selectbox("Smoke even when sick in bed", ["No", "Yes"])
        years_smoking = st.slider("Years of smoking", 0, 60, 10)
        quit_attempts = st.slider("Previous quit attempts", 0, 10, 1)
        stress_level = st.slider("Current stress level (1-10)", 1, 10, 5)
        age = st.number_input("Age", 18, 100, 40)
        gender = st.selectbox("Gender", ["Female", "Male"])
    
    gender_num = 1 if gender == "Male" else 0
    smoke_when_sick_num = 1 if smoke_when_sick == "Yes" else 0
    
    input_data = pd.DataFrame([{
        'cigs_per_day': cigs_per_day,
        'time_to_first': time_to_first_num,
        'difficulty_refraining': difficulty_refraining,
        'hardest_cigarette': hardest_cigarette_num,
        'smoke_when_sick': smoke_when_sick_num,
        'years_smoking': years_smoking,
        'quit_attempts': quit_attempts,
        'age': age,
        'gender': gender_num,
        'stress_level': stress_level
    }])
    
    if st.button("🔍 Assess Nicotine Risk", type="primary"):
        with st.spinner("Analyzing your responses..."):
            if nicotine_model:
                prediction = nicotine_model.predict(input_data)[0]
                proba = nicotine_model.predict_proba(input_data)[0][1]
                
                st.markdown("---")
                
                if proba >= 0.7:
                    risk_class = "risk-high"
                    risk_text = "High"
                    icon = "⚠️"
                elif proba >= 0.4:
                    risk_class = "risk-moderate"
                    risk_text = "Moderate"
                    icon = "⚡"
                else:
                    risk_class = "risk-low"
                    risk_text = "Low"
                    icon = "✅"
                
                st.markdown(f"""
                <div class="{risk_class}">
                    <h2>{icon} {risk_text} Risk of Nicotine Dependence</h2>
                    <h3>Risk Probability: {proba:.1%}</h3>
                    <p>Based on validated nicotine dependence scale</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Display risk meter
                st.pyplot(create_risk_meter(proba))
                
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("""
                    <div class="tip-box">
                        <h4>💡 Quitting Strategies</h4>
                        <ul>
                            <li>📅 Set a quit date</li>
                            <li>💊 Consider NRT (patches, gum, lozenges)</li>
                            <li>📱 Use quit apps (Smoke Free, QuitNow!)</li>
                            <li>👥 Join support groups</li>
                        </ul>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown("""
                    <div class="tip-box">
                        <h4>🎯 Benefits of Quitting</h4>
                        <ul>
                            <li>❤️ Heart rate normalizes in 20 minutes</li>
                            <li>🫁 Lung function improves in 3 months</li>
                            <li>💰 Save thousands of dollars yearly</li>
                            <li>👨‍👩‍👧 Protect family from secondhand smoke</li>
                        </ul>
                    </div>
                    """, unsafe_allow_html=True)

else:  # Screen/Internet Addiction
    st.markdown("## 📱 Screen/Internet Addiction Risk Assessment")
    st.markdown("Based on the **Internet Addiction Test (IAT)**")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Screen Time")
        screen_time_hours = st.slider("Daily screen time (hours)", 0.0, 24.0, 6.0, 0.5)
        social_media_hours = st.slider("Social media hours per day", 0.0, 12.0, 3.0, 0.5)
        gaming_hours = st.slider("Gaming hours per day", 0.0, 16.0, 2.0, 0.5)
        
        st.markdown("### 🔄 Behavioral Patterns")
        loss_of_control = st.slider("Loss of control over usage (1-10)", 1, 10, 3)
        neglect_activities = st.selectbox("Neglect daily activities for screen time", ["No", "Yes"])
        sleep_disruption = st.selectbox("Sleep disruption due to screens", ["No", "Yes"])
    
    with col2:
        st.markdown("### ⚠️ Problematic Use")
        reduction_attempts = st.slider("Failed reduction attempts (past year)", 0, 10, 1)
        preoccupation = st.selectbox("Preoccupied with screens when offline", ["No", "Yes"])
        escapism = st.selectbox("Use screens to escape problems", ["No", "Yes"])
        withdrawal_symptoms = st.selectbox("Withdrawal symptoms when offline", ["No", "Yes"])
        
        st.markdown("### 📋 Demographics")
        age = st.number_input("Age", 13, 65, 25)
        gender = st.selectbox("Gender", ["Female", "Male"])
        employed = st.selectbox("Employment status", ["Employed", "Student/Unemployed"])
    
    gender_num = 1 if gender == "Male" else 0
    employed_num = 1 if employed == "Employed" else 0
    neglect_activities_num = 1 if neglect_activities == "Yes" else 0
    sleep_disruption_num = 1 if sleep_disruption == "Yes" else 0
    preoccupation_num = 1 if preoccupation == "Yes" else 0
    escapism_num = 1 if escapism == "Yes" else 0
    withdrawal_symptoms_num = 1 if withdrawal_symptoms == "Yes" else 0
    
    input_data = pd.DataFrame([{
        'screen_time_hours': screen_time_hours,
        'social_media_hours': social_media_hours,
        'gaming_hours': gaming_hours,
        'loss_of_control': loss_of_control,
        'neglect_activities': neglect_activities_num,
        'sleep_disruption': sleep_disruption_num,
        'reduction_attempts': reduction_attempts,
        'preoccupation': preoccupation_num,
        'escapism': escapism_num,
        'withdrawal_symptoms': withdrawal_symptoms_num,
        'age': age,
        'gender': gender_num,
        'employed': employed_num
    }])
    
    if st.button("🔍 Assess Screen Addiction Risk", type="primary"):
        with st.spinner("Analyzing your responses..."):
            if screen_model:
                prediction = screen_model.predict(input_data)[0]
                proba = screen_model.predict_proba(input_data)[0][1]
                
                st.markdown("---")
                
                if proba >= 0.7:
                    risk_class = "risk-high"
                    risk_text = "High"
                    icon = "⚠️"
                elif proba >= 0.4:
                    risk_class = "risk-moderate"
                    risk_text = "Moderate"
                    icon = "⚡"
                else:
                    risk_class = "risk-low"
                    risk_text = "Low"
                    icon = "✅"
                
                st.markdown(f"""
                <div class="{risk_class}">
                    <h2>{icon} {risk_text} Risk of Screen/Internet Addiction</h2>
                    <h3>Risk Probability: {proba:.1%}</h3>
                    <p>Based on Internet Addiction Test criteria</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Display risk meter
                st.pyplot(create_risk_meter(proba))
                
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("""
                    <div class="tip-box">
                        <h4>📱 Digital Wellness Tips</h4>
                        <ul>
                            <li>⏰ Set screen time limits</li>
                            <li>🚫 Create device-free zones</li>
                            <li>🎯 Schedule offline activities</li>
                            <li>📵 Use app blockers</li>
                        </ul>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown("""
                    <div class="tip-box">
                        <h4>🎮 Healthy Alternatives</h4>
                        <ul>
                            <li>🏃 Outdoor exercise and nature walks</li>
                            <li>📚 Reading physical books</li>
                            <li>🎨 Creative hobbies</li>
                            <li>🤝 In-person social activities</li>
                        </ul>
                    </div>
                    """, unsafe_allow_html=True)

# Footer
st.markdown("""
<div class="footer">
    <p>⚠️ <strong>Medical Disclaimer:</strong> This tool is for educational purposes only. 
    It is not a substitute for professional medical advice, diagnosis, or treatment.</p>
    <p>Made with ❤️ for addiction awasreness and prevention</p>
</div>
""", unsafe_allow_html=True)