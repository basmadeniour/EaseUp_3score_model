import streamlit as st
import joblib
import numpy as np
import warnings
import base64
import os
from collections import deque

# إخفاء جميع التحذيرات
warnings.filterwarnings('ignore')

# =========================
# PAGE CONFIG
# =========================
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
# MINIMAL UI - TEAL & BLACK THEME
# =========================
st.markdown("""
<style>
/* Hide unnecessary Streamlit elements */
#MainMenu, footer, header {
    visibility: hidden;
}

/* Main container */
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

/* Header container */
.header-container {
    text-align: center;
    margin-bottom: 20px;
    background: transparent;
}

/* Logo image */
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

/* Answer buttons */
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

img {
    border: none;
    outline: none;
    background: transparent;
}
</style>
""", unsafe_allow_html=True)

# =========================
# LOAD MODEL - SINGLE SOURCE OF TRUTH
# =========================
@st.cache_resource
def load_model():
    """Load the trained V13 model"""
    from V14 import ClinicalDepressionScreenerV14
    
    model_paths = [
        "models/depression_v14_ordinal_clinical.joblib",
    ]
    
    for model_path in model_paths:
        if os.path.exists(model_path):
            try:
                model = ClinicalDepressionScreenerV14()
                model.load_model(model_path)
                return model
            except Exception as e:
                continue
    
    st.error("Model not found. Please train the model first using: python V13.py")
    return None

model = load_model()

# =========================
# SESSION STATE - ALL STATE MANAGED BY UI ONLY
# =========================
def init_session_state():
    """Initialize session state - UI only, no logic duplication"""
    if "user_data" not in st.session_state:
        st.session_state.user_data = {}
    
    if "asked_questions" not in st.session_state:
        st.session_state.asked_questions = set()
    
    if "questions_history" not in st.session_state:
        st.session_state.questions_history = []
    
    if "entropy_history" not in st.session_state:
        st.session_state.entropy_history = deque(maxlen=10)
    
    if "assessment_complete" not in st.session_state:
        st.session_state.assessment_complete = False
    
    if "final_result" not in st.session_state:
        st.session_state.final_result = None
    
    if "current_question" not in st.session_state:
        st.session_state.current_question = None
    
    if "current_answer" not in st.session_state:
        st.session_state.current_answer = None

init_session_state()

# =========================
# DISPLAY HEADER
# =========================
def display_header():
    logo_base64 = get_logo_base64()
    
    if logo_base64:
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
        st.markdown(
            f"""
            <div class="header-container">
                <h1 class="main-title">EaseUp</h1>
                <p class="subtitle">mental health screener</p>
            </div>
            """,
            unsafe_allow_html=True
        )

display_header()

# =========================
# CHECK IF MODEL IS LOADED
# =========================
if model is None:
    st.error("Model not loaded. Please ensure the model file exists.")
    st.stop()

# =========================
# MAIN FLOW - UI ONLY, ALL LOGIC IN MODEL
# =========================
if st.session_state.assessment_complete:
    # Display final result
    result = st.session_state.final_result
    
    st.markdown(
        f"""
        <div class="result-card">
            <h2 style="color:#64c3bf; font-size:1.8rem; margin-bottom:10px;">{result['diagnosis']}</h2>
            <p style="color:#FFFFFF; font-size:15px; line-height:1.5;">
                Confidence: {result['confidence']:.1%}<br>
                Entropy: {result['entropy']:.3f}
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Display recommendations based on diagnosis
    diagnosis = result['diagnosis']
    if 'Severe' in diagnosis:
        st.markdown(
            """
            <div class="safety-alert">
                <p style="color:#64c3bf; margin:0;">SEVERE depression indicators. Professional consultation is strongly recommended.</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    elif 'Mild' in diagnosis:
        st.markdown(
            """
            <div class="safety-alert">
                <p style="color:#64c3bf; margin:0;">Mild symptoms detected. Consider self-care, stress management, and monitoring.</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    elif 'Uncertain' in diagnosis:
        st.markdown(
            """
            <div class="safety-alert">
                <p style="color:#64c3bf; margin:0;">Uncertain prediction. Please consider consulting a professional.</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            """
            <div class="safety-alert">
                <p style="color:#64c3bf; margin:0;">Your mental state appears healthy. Maintain good habits and regular self-care.</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    
    # Display probabilities
    st.markdown("### Probabilities")
    for label, prob in result['probabilities'][:3]:
        if prob > 0.01:
            st.progress(prob, text=f"{label}: {prob:.1%}")
    
    # Restart button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("<div class='restart-button'>", unsafe_allow_html=True)
        if st.button("Start Over", use_container_width=True):
            # Clear all session state
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

else:
    # Check if we need to run a step
    if st.session_state.current_question is None:
        # Run one step using the model
        step_result = model.run_step(
            st.session_state.user_data,
            st.session_state.asked_questions,
            st.session_state.questions_history,
            st.session_state.entropy_history
        )
        
        if step_result['status'] == 'complete':
            st.session_state.assessment_complete = True
            st.session_state.final_result = step_result['result']
            st.rerun()
        else:
            st.session_state.current_question = step_result['next_question']
    
    # Display current question
    current_q = st.session_state.current_question
    q_text = model.questions_mapping.get(current_q, current_q)
    
    st.markdown(f'<div class="question">{q_text}</div>', unsafe_allow_html=True)
    
    # Safety warning for sensitive questions
    if current_q in model.safety_questions:
        st.markdown("<div class='warning-text'>This question helps us ensure your safety.</div>", unsafe_allow_html=True)
    
    # Answer buttons
    labels = ["Never", "Rarely", "Sometimes", "Often", "Always"]
    cols = st.columns(5)
    
    for i, col in enumerate(cols):
        if col.button(labels[i], key=f"{current_q}_{i}", use_container_width=True):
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
                # Update state using model
                st.session_state.user_data = model.update_state(
                    st.session_state.user_data,
                    current_q,
                    st.session_state.current_answer
                )
                st.session_state.asked_questions.add(current_q)
                st.session_state.questions_history.append({
                    'q': current_q,
                    'a': st.session_state.current_answer,
                    'a_text': model.answer_options.get(st.session_state.current_answer, "Unknown")
                })
                
                # Check safety
                risk, factors = model.check_safety(st.session_state.user_data)
                if risk >= 3:
                    # Crisis detected - force completion
                    result = model.get_prediction(st.session_state.user_data)
                    st.session_state.assessment_complete = True
                    st.session_state.final_result = result
                    st.rerun()
                
                # Reset for next question
                st.session_state.current_answer = None
                st.session_state.current_question = None
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)
    
    # Show progress (questions answered)
    questions_count = len(st.session_state.questions_history)
    if questions_count > 0:
        st.caption(f"Questions answered: {questions_count}")