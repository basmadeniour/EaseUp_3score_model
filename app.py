import streamlit as st
import joblib
import numpy as np
import warnings
import base64
import os
from collections import deque

warnings.filterwarnings('ignore')

def get_favicon():
    logo_paths = ["logo.png", "assets/logo.png", "images/logo.png", "static/logo.png"]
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

def get_background_image():
    possible_paths = ["bg.jpg", "background.jpg", "assets/bg.jpg", "images/bg.jpg", "static/bg.jpg", "bg.png", "background.png", "assets/background.jpg"]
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

def get_logo_base64():
    logo_paths = ["logo.png", "assets/logo.png", "images/logo.png", "static/logo.png"]
    for path in logo_paths:
        if os.path.exists(path):
            try:
                with open(path, "rb") as image_file:
                    return base64.b64encode(image_file.read()).decode()
            except Exception as e:
                continue
    return None

st.markdown("""
<style>
#MainMenu, footer, header {
    visibility: hidden;
}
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
.header-container {
    text-align: center;
    margin-bottom: 20px;
    background: transparent;
}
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
.main-title {
    text-align: center;
    color: #64c3bf !important;
    font-size: 2.5rem !important;
    font-weight: 500 !important;
    margin-bottom: 0.2rem;
    letter-spacing: 2px;
}
.subtitle {
    text-align: center;
    color: #64c3bf;
    font-size: 14px;
    margin-top: -8px;
    opacity: 0.8;
}
.question {
    font-size: 22px;
    font-weight: 400;
    text-align: center;
    color: #FFFFFF;
    line-height: 1.5;
    margin: 2rem 0;
}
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
.next-button button {
    background: linear-gradient(135deg, #64c3bf, #4aa8a4);
    min-height: 50px;
    font-size: 16px;
    font-weight: 600;
}
.result-card {
    background: rgba(100, 195, 191, 0.08);
    border: 1px solid rgba(100, 195, 191, 0.3);
    border-radius: 20px;
    padding: 25px;
    text-align: center;
    margin-top: 20px;
}
.safety-alert {
    background: rgba(100, 195, 191, 0.15);
    border: 1px solid rgba(100, 195, 191, 0.5);
    padding: 15px;
    border-radius: 16px;
    text-align: center;
    margin-top: 20px;
}
.warning-text {
    color: #64c3bf;
    text-align: center;
    font-size: 13px;
    margin-bottom: 20px;
}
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
.score-container {
    display: flex;
    justify-content: space-between;
    gap: 15px;
    margin: 20px 0;
}
.score-card {
    background: rgba(100, 195, 191, 0.1);
    border-radius: 16px;
    padding: 15px;
    text-align: center;
    flex: 1;
}
.score-value {
    font-size: 32px;
    font-weight: bold;
    color: #64c3bf;
}
.score-label {
    font-size: 12px;
    color: #aaa;
    margin-top: 5px;
}
.progress-bar-container {
    background: rgba(255,255,255,0.1);
    border-radius: 10px;
    height: 8px;
    margin: 10px 0;
}
.progress-bar {
    background: #64c3bf;
    border-radius: 10px;
    height: 8px;
    transition: width 0.3s ease;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    from V14 import ExtendedDepressionScreener
    
    model_paths = [
        "models/depression_v14_ordinal_clinical.joblib",
    ]
    
    import sys
    sys.path.append("D:/FCIS/3rd/2nd term/SW2/EaseUp/models/Survey Model")
    
    for model_path in model_paths:
        full_path = os.path.join("D:/FCIS/3rd/2nd term/SW2/EaseUp/models/Survey Model", model_path)
        if os.path.exists(full_path):
            try:
                model = ExtendedDepressionScreener()
                model.load_model(full_path)
                return model
            except Exception as e:
                continue
    
    st.error("Model not found. Please train the model first.")
    return None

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

def display_scores(scores):
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="score-card">
            <div class="score-value">{scores['depression_score']:.1f}</div>
            <div class="score-label">Depression</div>
            <div class="progress-bar-container">
                <div class="progress-bar" style="width: {scores['depression_score']}%;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="score-card">
            <div class="score-value">{scores['anxiety_score']:.1f}</div>
            <div class="score-label">Anxiety</div>
            <div class="progress-bar-container">
                <div class="progress-bar" style="width: {scores['anxiety_score']}%;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="score-card">
            <div class="score-value">{scores['stress_score']:.1f}</div>
            <div class="score-label">Stress</div>
            <div class="progress-bar-container">
                <div class="progress-bar" style="width: {scores['stress_score']}%;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

model = load_model()

def init_session_state():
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
display_header()

if model is None:
    st.error("Model not loaded. Please ensure the model file exists.")
    st.stop()

if st.session_state.assessment_complete:
    result = st.session_state.final_result
    
    scores = model.get_extended_scores(st.session_state.user_data)
    
    st.markdown(f"""
    <div class="result-card">
        <h2 style="color:#64c3bf; font-size:1.8rem; margin-bottom:15px;">{result['diagnosis']}</h2>
        <p style="color:#ccc;">Confidence: {result['confidence']:.1%}</p>
    </div>
    """, unsafe_allow_html=True)
    
    display_scores(scores)
    
    risk_level = scores['severity_level']
    if risk_level == "Severe":
        recommendation = "Severe symptoms detected. Professional consultation is strongly recommended."
        alert_class = "safety-alert"
    elif risk_level == "Mild":
        recommendation = "Mild symptoms detected. Consider self-care, stress management, and monitoring."
        alert_class = "safety-alert"
    else:
        recommendation = "Your mental state appears healthy. Maintain good habits and regular self-care."
        alert_class = "safety-alert"
    
    st.markdown(f"""
    <div class="{alert_class}">
        <p style="color:#64c3bf; margin:0; font-size:16px;">{recommendation}</p>
    </div>
    """, unsafe_allow_html=True)
    
    if scores['interpretation']['recommendations']:
        with st.expander("View Detailed Recommendations"):
            for rec in scores['interpretation']['recommendations']:
                st.write(f"• {rec}")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("<div class='restart-button'>", unsafe_allow_html=True)
        if st.button("Start Over", use_container_width=True):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

else:
    if st.session_state.current_question is None:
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
    
    current_q = st.session_state.current_question
    q_text = model.questions_mapping.get(current_q, current_q)
    
    st.markdown(f'<div class="question">{q_text}</div>', unsafe_allow_html=True)
    
    if current_q in model.safety_questions:
        st.markdown("<div class='warning-text'>This question helps us ensure your safety.</div>", unsafe_allow_html=True)
    
    labels = ["Never", "Rarely", "Sometimes", "Often", "Always"]
    cols = st.columns(5)
    
    for i, col in enumerate(cols):
        if col.button(labels[i], key=f"{current_q}_{i}", use_container_width=True):
            st.session_state.current_answer = i
            st.rerun()
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("<div class='next-button'>", unsafe_allow_html=True)
        if st.button("Continue", use_container_width=True):
            if st.session_state.current_answer is None:
                st.warning("Please select an answer")
            else:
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
                
                risk, factors = model.check_safety(st.session_state.user_data)
                if risk >= 3:
                    result = model.get_prediction(st.session_state.user_data)
                    st.session_state.assessment_complete = True
                    st.session_state.final_result = result
                    st.rerun()
                
                st.session_state.current_answer = None
                st.session_state.current_question = None
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)
    
    questions_count = len(st.session_state.questions_history)
    if questions_count > 0:
        st.caption(f"Question {questions_count + 1} of up to 8")