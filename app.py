import streamlit as st
import joblib
import pandas as pd
import numpy as np
import warnings
import base64
import os
import random
from collections import Counter
from PIL import Image
import io

# إخفاء جميع التحذيرات
warnings.filterwarnings('ignore')

# =========================
# PAGE CONFIG
# =========================
# Try to load logo for favicon
def get_favicon():
    logo_paths = [
        "logo.png", "assets/logo.png", "images/logo.png", "static/logo.png"
    ]
    for path in logo_paths:
        if os.path.exists(path):
            return path
    return None

favicon_path = get_favicon()
if favicon_path:
    st.set_page_config(
        page_title="EaseUp | Mental Health Screener",
        page_icon=favicon_path,
        layout="centered"
    )
else:
    st.set_page_config(
        page_title="EaseUp | Mental Health Screener",
        page_icon="🌿",
        layout="centered"
    )

# =========================
# FUNCTION TO GET BACKGROUND IMAGE
# =========================
def get_background_image():
    possible_paths = [
        "bg.jpg", "background.jpg", "assets/bg.jpg", "images/bg.jpg",
        "static/bg.jpg", "bg.png", "background.png", "assets/background.jpg"
    ]
    for path in possible_paths:
        if os.path.exists(path):
            return path
    return None

def set_background_image():
    bg_path = get_background_image()
    if bg_path:
        try:
            with open(bg_path, "rb") as image_file:
                encoded_string = base64.b64encode(image_file.read()).decode()
            bg_css = f"""
            <style>
            .stApp {{
                background: linear-gradient(rgba(0, 0, 0, 0.85), rgba(0, 0, 0, 0.85)), 
                            url("data:image/{'png' if bg_path.endswith('.png') else 'jpeg'};base64,{encoded_string}");
                background-size: cover;
                background-position: center;
                background-attachment: fixed;
            }}
            </style>
            """
            st.markdown(bg_css, unsafe_allow_html=True)
            return True
        except Exception as e:
            pass
    
    st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #0D0D0D 0%, #1a1a2e 100%);
    }
    </style>
    """, unsafe_allow_html=True)
    return False

set_background_image()

# =========================
# FUNCTION TO GET LOGO AS BASE64
# =========================
def get_logo_base64():
    logo_paths = [
        "logo.png", "assets/logo.png", "images/logo.png", "static/logo.png"
    ]
    for path in logo_paths:
        if os.path.exists(path):
            try:
                with open(path, "rb") as image_file:
                    return base64.b64encode(image_file.read()).decode()
            except Exception as e:
                continue
    return None

# =========================
# MINIMAL UI - TEAL & BLACK THEME (NO BLACK BOX AROUND LOGO)
# =========================
st.markdown("""
<style>
/* Hide unnecessary Streamlit elements */
#MainMenu, footer, header {
    visibility: hidden;
}

/* Main container - removed background from container to show logo clearly */
.block-container {
    max-width: 650px;
    margin: auto;
    background: rgba(13, 13, 13, 0.92);
    padding: 2rem;
    border-radius: 24px;
    backdrop-filter: blur(12px);
    box-shadow: 0 0 40px rgba(100, 195, 191, 0.15);
    border: 1px solid rgba(100, 195, 191, 0.2);
}

/* Header container - no background */
.header-container {
    text-align: center;
    margin-bottom: 20px;
    background: transparent;
}

/* Logo image - LARGER, no background, no box */
.logo-img {
    width: 180px;
    height: auto;
    margin-bottom: 15px;
    transition: transform 0.3s ease;
    filter: drop-shadow(0 0 10px rgba(100, 195, 191, 0.3));
    background: transparent;
}

.logo-img:hover {
    transform: scale(1.05);
    filter: drop-shadow(0 0 20px rgba(100, 195, 191, 0.5));
}

/* Title */
.main-title {
    text-align: center;
    color: #64c3bf !important;
    font-size: 2.5rem !important;
    font-weight: 500 !important;
    margin-bottom: 0.2rem;
    letter-spacing: 2px;
}

/* Subtitle */
.subtitle {
    text-align: center;
    color: #64c3bf;
    font-size: 14px;
    margin-top: -8px;
    opacity: 0.8;
}

/* Question text */
.question {
    font-size: 22px;
    font-weight: 400;
    text-align: center;
    color: #FFFFFF;
    line-height: 1.5;
    margin: 2rem 0;
}

/* Answer buttons - Default state */
.stButton button {
    background: linear-gradient(135deg, #64c3bf, #4aa8a4);
    color: white;
    border: none;
    border-radius: 40px;
    padding: 14px 8px;
    font-size: 14px;
    font-weight: 500;
    transition: all 0.3s ease;
    width: 100%;
    cursor: pointer;
    white-space: normal;
    word-wrap: break-word;
    line-height: 1.3;
    min-height: 65px;
}

/* Answer buttons - Hover state */
.stButton button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(100, 195, 191, 0.4);
    background: linear-gradient(135deg, #7dd4d0, #64c3bf);
}

/* Next button */
.next-button button {
    background: linear-gradient(135deg, #64c3bf, #4aa8a4);
    min-height: 50px;
    font-size: 16px;
    font-weight: 600;
}

/* Result card */
.result-card {
    background: rgba(100, 195, 191, 0.08);
    border: 1px solid rgba(100, 195, 191, 0.3);
    border-radius: 20px;
    padding: 25px;
    text-align: center;
    margin-top: 20px;
}

/* Safety alert */
.safety-alert {
    background: rgba(100, 195, 191, 0.15);
    border: 1px solid rgba(100, 195, 191, 0.5);
    padding: 15px;
    border-radius: 16px;
    text-align: center;
    margin-top: 20px;
}

/* Warning text */
.warning-text {
    color: #64c3bf;
    text-align: center;
    font-size: 13px;
    margin-bottom: 20px;
}

/* Restart button */
.restart-button button {
    background: rgba(100, 195, 191, 0.15);
    border: 1px solid rgba(100, 195, 191, 0.4);
    min-height: 45px;
}

.restart-button button:hover {
    background: rgba(100, 195, 191, 0.3);
    transform: none;
    box-shadow: none;
}

/* Remove any default image borders */
img {
    border: none;
    outline: none;
    background: transparent;
}
</style>
""", unsafe_allow_html=True)

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_model():
    model_data = joblib.load("models/depression_v12_adaptive_ordinal_clinical_20260410_234832.joblib")
    return model_data

model_data = load_model()

# Extract components from dictionary
model = model_data["best_model"]
scaler = model_data["scaler"]
feature_names = model_data["feature_names"]
questions_mapping = model_data["questions_mapping"]
indirect_questions = model_data["indirect_questions"]
safety_questions = model_data.get("safety_questions", ["Self_Harm_Thoughts"])
feature_means = model_data.get("feature_means", {})
class_names = model_data.get("class_names", ["Not Depressed", "Mild", "Severe"])
answer_options = model_data.get("answer_options", {0: "Never", 1: "Rarely", 2: "Sometimes", 3: "Often", 4: "Always"})
mode = model_data.get("mode", "clinical")

# =========================
# SESSION STATE
# =========================
if "answers" not in st.session_state:
    st.session_state.answers = {}

if "asked" not in st.session_state:
    st.session_state.asked = set()

if "history" not in st.session_state:
    st.session_state.history = []

if "done" not in st.session_state:
    st.session_state.done = False

if "safety_triggered" not in st.session_state:
    st.session_state.safety_triggered = False

if "current_answer" not in st.session_state:
    st.session_state.current_answer = None

if "current_question" not in st.session_state:
    st.session_state.current_question = None

# =========================
# FEATURE ENGINEERING
# =========================
def engineer_features(df):
    df = df.copy()
    
    anxiety_cols = ['Anxious_On_Edge', 'Unable_Stop_Worrying', 'Trouble_Relaxing',
                    'Easily_Annoyed', 'Worry_Too_Much', 'Restless_Cannot_Sit', 'Afraid_Something_Awful']
    available_anxiety = [c for c in anxiety_cols if c in df.columns]
    if len(available_anxiety) > 0:
        anxiety_data = df[available_anxiety]
        df['Anxiety_Mean'] = anxiety_data.mean(axis=1)
        df['Anxiety_Std'] = anxiety_data.std(axis=1).fillna(0)
        df['Anxiety_Max'] = anxiety_data.max(axis=1)
    
    stress_cols = ['Upset_Academic_Issues', 'Unable_Control_Academic', 'Cannot_Cope_Academic_Tasks',
                   'Academic_Difficulties_Piling', 'Angered_Bad_Performance']
    available_stress = [c for c in stress_cols if c in df.columns]
    if len(available_stress) > 0:
        stress_data = df[available_stress]
        df['Stress_Mean'] = stress_data.mean(axis=1)
        df['Stress_Max'] = stress_data.max(axis=1)
    
    perf_cols = ['Confident_Handle_Problems', 'Things_Going_Your_Way', 
                 'Control_Irritations', 'Academic_Performance_Top']
    available_perf = [c for c in perf_cols if c in df.columns]
    if len(available_perf) > 0:
        perf_data = df[available_perf]
        df['Performance_Mean'] = perf_data.mean(axis=1)
    
    if 'Anxiety_Mean' in df.columns and 'Stress_Mean' in df.columns:
        df['Risk_Index'] = (df['Anxiety_Mean'] + df['Stress_Mean']) / 2
    elif 'Anxiety_Mean' in df.columns:
        df['Risk_Index'] = df['Anxiety_Mean']
    elif 'Stress_Mean' in df.columns:
        df['Risk_Index'] = df['Stress_Mean']
    else:
        df['Risk_Index'] = 0
    
    if 'Anxiety_Mean' in df.columns and 'Stress_Mean' in df.columns:
        df['Anxiety_Stress_Interaction'] = df['Anxiety_Mean'] * df['Stress_Mean']
    else:
        df['Anxiety_Stress_Interaction'] = 0
    
    if 'Stress_Mean' in df.columns and 'Performance_Mean' in df.columns:
        df['Stress_Performance_Gap'] = df['Stress_Mean'] - df['Performance_Mean']
    else:
        df['Stress_Performance_Gap'] = 0
    
    numeric_cols = df.select_dtypes(include=['number']).columns
    df[numeric_cols] = df[numeric_cols].fillna(0)
    
    return df

def prepare_features_for_prediction(user_data):
    df = pd.DataFrame([user_data])
    df = engineer_features(df)
    
    for f in feature_names:
        if f not in df.columns:
            df[f] = feature_means.get(f, 0)
    
    df = df[feature_names]
    X = df.values
    X_scaled = scaler.transform(X)
    
    return X_scaled

def predict_proba(user_data):
    X_scaled = prepare_features_for_prediction(user_data)
    return model.predict_proba(X_scaled)[0]

def get_question_domain(question):
    domains = {
        'academic_stress': ['Upset_Academic_Issues', 'Unable_Control_Academic', 
                            'Cannot_Cope_Academic_Tasks', 'Academic_Difficulties_Piling'],
        'academic_performance': ['Confident_Handle_Problems', 'Things_Going_Your_Way',
                                  'Control_Irritations', 'Academic_Performance_Top', 'Angered_Bad_Performance'],
        'anxiety': ['Anxious_On_Edge', 'Unable_Stop_Worrying', 'Trouble_Relaxing',
                    'Easily_Annoyed', 'Worry_Too_Much', 'Restless_Cannot_Sit', 'Afraid_Something_Awful'],
        'safety': ['Self_Harm_Thoughts']
    }
    for domain, questions in domains.items():
        if question in questions:
            return domain
    return 'other'

def get_next_question():
    if 'Self_Harm_Thoughts' not in st.session_state.asked and len(st.session_state.answers) >= 3:
        return 'Self_Harm_Thoughts'
    
    candidates = []
    for q in questions_mapping.keys():
        if q in st.session_state.asked:
            continue
        utility = 1.0
        domain = get_question_domain(q)
        domain_asked = sum(1 for a in st.session_state.asked if get_question_domain(a) == domain)
        utility *= (1 / (1 + domain_asked * 0.3))
        candidates.append((q, utility))
    
    if not candidates:
        return None
    
    candidates.sort(key=lambda x: x[1], reverse=True)
    top_k = min(3, len(candidates))
    top_candidates = candidates[:top_k]
    weights = [max(0.1, u) for _, u in top_candidates]
    total = sum(weights)
    probs = [w / total for w in weights]
    selected_idx = np.random.choice(len(top_candidates), p=probs)
    
    return top_candidates[selected_idx][0]

def should_stop():
    if len(st.session_state.answers) < 5:
        return False
    if len(st.session_state.answers) >= 8:
        return True
    
    asked_domains = set(get_question_domain(q) for q in st.session_state.asked)
    if len(asked_domains) < 2:
        return False
    
    proba = predict_proba(st.session_state.answers)
    entropy = -np.sum(proba * np.log2(proba + 1e-10))
    max_entropy = np.log2(len(proba))
    normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0
    confidence = np.max(proba)
    
    return normalized_entropy < 0.3 and confidence > 0.85

def check_safety():
    self_harm = st.session_state.answers.get('Self_Harm_Thoughts', 0)
    if self_harm >= 3:
        return True, self_harm
    return False, None

# =========================
# DISPLAY HEADER WITH LARGE LOGO (NO BLACK BOX)
# =========================
def display_header():
    logo_base64 = get_logo_base64()
    
    if logo_base64:
        # With logo - LARGER size (180px)
        st.markdown(
            f"""
            <div class="header-container">
                <img src="data:image/png;base64,{logo_base64}" class="logo-img" style="background: transparent;">
                <h1 class="main-title">EaseUp</h1>
                <p class="subtitle">mental health screener</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        # Without logo (text only)
        st.markdown(
            f"""
            <div class="header-container">
                <h1 class="main-title">EaseUp</h1>
                <p class="subtitle">mental health screener</p>
            </div>
            """,
            unsafe_allow_html=True
        )

# Display header at the beginning
display_header()

# =========================
# MAIN FLOW
# =========================
if st.session_state.done:
    # Final prediction
    proba = predict_proba(st.session_state.answers)
    pred_idx = np.argmax(proba)
    confidence = np.max(proba)
    prediction = class_names[pred_idx]
    
    recommendations = {
        "Not Depressed": "Your mental state appears healthy. Maintain good habits and regular self-care.",
        "Mild": "Mild symptoms detected. Consider self-care, stress management, and monitoring.",
        "Severe": "Severe depression indicators. Professional consultation is strongly recommended."
    }
    
    # Display result in elegant card
    st.markdown(
        f"""
        <div class="result-card">
            <h2 style="color:#64c3bf; font-size:1.8rem; margin-bottom:10px;">{prediction}</h2>
            <p style="color:#FFFFFF; font-size:15px; line-height:1.5;">
                {recommendations.get(prediction, "Please consult a professional.")}
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Safety alert if needed
    safety_triggered, safety_score = check_safety()
    if safety_triggered:
        st.markdown(
            f"""
            <div class="safety-alert">
                <p style="color:#64c3bf; margin:0;">Please reach out to a mental health professional for support.</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    
    # Restart button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("<div class='restart-button'>", unsafe_allow_html=True)
        if st.button("Start Over", use_container_width=True):
            st.session_state.answers = {}
            st.session_state.asked = set()
            st.session_state.history = []
            st.session_state.done = False
            st.session_state.safety_triggered = False
            st.session_state.current_answer = None
            st.session_state.current_question = None
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

else:
    if should_stop():
        st.session_state.done = True
        st.rerun()
    
    # Lock the current question
    if st.session_state.current_question is None:
        next_q = get_next_question()
        if next_q is None:
            st.session_state.done = True
            st.rerun()
        st.session_state.current_question = next_q
    
    # Use the locked question
    next_q = st.session_state.current_question
    q_text = questions_mapping.get(next_q, next_q)
    
    # Display question
    st.markdown(f'<div class="question">{q_text}</div>', unsafe_allow_html=True)
    
    # Safety warning for sensitive questions
    if next_q in safety_questions:
        st.markdown("<div class='warning-text'>This question helps us ensure your safety.</div>", unsafe_allow_html=True)
    
    # Answer buttons
    labels = ["Never", "Rarely", "Sometimes", "Often", "Always"]
    cols = st.columns(5)
    
    for i, col in enumerate(cols):
        button_key = f"{next_q}_{i}"
        is_selected = (st.session_state.current_answer == i)
        
        if is_selected:
            st.markdown("""
            <style>
            div[data-testid="column"]:nth-child({}) button {{
                background: linear-gradient(135deg, #a8e0dd, #7dd4d0) !important;
                transform: scale(1.02);
            }}
            </style>
            """.format(i+1), unsafe_allow_html=True)
        
        if col.button(labels[i], key=button_key, use_container_width=True):
            st.session_state.current_answer = i
            st.rerun()
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Next button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("<div class='next-button'>", unsafe_allow_html=True)
        if st.button("Continue", use_container_width=True):
            if st.session_state.current_answer is None:
                st.warning("Please select an answer")
            else:
                # Save answer with the locked question
                st.session_state.answers[next_q] = st.session_state.current_answer
                st.session_state.asked.add(next_q)
                st.session_state.history.append({
                    'q': next_q, 
                    'a': st.session_state.current_answer
                })
                # Reset for next question
                st.session_state.current_answer = None
                st.session_state.current_question = None
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)