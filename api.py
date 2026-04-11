from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict, List, Optional, Any
import joblib
import pandas as pd
import numpy as np
import uuid
from collections import deque
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Clinical Depression Screener API",
    description="Adaptive clinical depression screening with uncertainty-driven question selection",
    version="13.0"
)

# Add CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================
# Data Models
# =========================

class AssessmentState:
    """Store assessment state between API calls"""
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.user_data: Dict[str, float] = {}
        self.asked_questions: List[str] = []
        self.questions_history: List[Dict] = []
        self.entropy_history: deque = deque(maxlen=10)
        self.assessment_complete: bool = False
        self.final_result: Optional[Dict] = None


class UserInput(BaseModel):
    """Input for direct prediction - matches V13 features"""
    Anxious_On_Edge: float = Field(0, ge=0, le=4)
    Unable_Stop_Worrying: float = Field(0, ge=0, le=4)
    Trouble_Relaxing: float = Field(0, ge=0, le=4)
    Easily_Annoyed: float = Field(0, ge=0, le=4)
    Worry_Too_Much: float = Field(0, ge=0, le=4)
    Restless_Cannot_Sit: float = Field(0, ge=0, le=4)
    Afraid_Something_Awful: float = Field(0, ge=0, le=4)
    Upset_Academic_Issues: float = Field(0, ge=0, le=4)
    Unable_Control_Academic: float = Field(0, ge=0, le=4)
    Cannot_Cope_Academic_Tasks: float = Field(0, ge=0, le=4)
    Confident_Handle_Problems: float = Field(0, ge=0, le=4)
    Things_Going_Your_Way: float = Field(0, ge=0, le=4)
    Control_Irritations: float = Field(0, ge=0, le=4)
    Academic_Performance_Top: float = Field(0, ge=0, le=4)
    Angered_Bad_Performance: float = Field(0, ge=0, le=4)
    Academic_Difficulties_Piling: float = Field(0, ge=0, le=4)
    Nervous_Academic_Pressure: float = Field(0, ge=0, le=4)
    Self_Harm_Thoughts: float = Field(0, ge=0, le=4)


class AnswerRequest(BaseModel):
    """Request model for submitting an answer"""
    session_id: str
    question: str
    answer: int = Field(..., ge=0, le=4)


class StartResponse(BaseModel):
    """Response model for starting assessment"""
    session_id: str
    status: str
    question: Optional[str] = None
    question_text: Optional[str] = None
    answer_options: Optional[Dict[int, str]] = None


class NextQuestionResponse(BaseModel):
    """Response model for next question"""
    status: str
    question: Optional[str] = None
    question_text: Optional[str] = None
    answer_options: Optional[Dict[int, str]] = None
    result: Optional[Dict[str, Any]] = None


class PredictionResponse(BaseModel):
    """Response model for prediction"""
    prediction: str
    probabilities: List[float]
    confidence: float
    entropy: float
    uncertain: bool


# =========================
# Load Model - Single Source of Truth
# =========================

print("=" * 80)
print("LOADING CLINICAL DEPRESSION SCREENER V13")
print("=" * 80)

# Import model class
import sys
import os
sys.path.append(os.path.dirname(__file__))

# Try to import from different possible file names
ModelClass = None
for module_name in ['V14', 'ClinicalDepressionScreenerV14', 'model_v14_production']:
    try:
        module = __import__(module_name)
        if hasattr(module, 'ClinicalDepressionScreenerV14'):
            ModelClass = getattr(module, 'ClinicalDepressionScreenerV14')
            print(f"Imported from {module_name}.py")
            break
    except ImportError:
        continue

if ModelClass is None:
    raise ImportError("Could not find ClinicalDepressionScreenerV14 class")

# Load the trained model
model = None
model_paths = [
    "models/depression_v14_ordinal_clinical.joblib",
]

for model_path in model_paths:
    if os.path.exists(model_path):
        try:
            model = ModelClass()
            model.load_model(model_path)
            print(f"Model loaded successfully from {model_path}")
            print(f"Model version: {model.model_metadata.get('version', 'unknown')}")
            print(f"Features: {len(model.feature_names)}")
            print(f"Classes: {model.class_names}")
            break
        except Exception as e:
            print(f"Error loading from {model_path}: {e}")
            continue

if model is None:
    print("WARNING: No model found. API will run in fallback mode.")
    print("Please train the model first using: python V12.py")


# =========================
# Session Management
# =========================

active_sessions: Dict[str, AssessmentState] = {}


@app.on_event("shutdown")
def shutdown_event():
    """Clean up on server shutdown"""
    logger.info("Shutting down API server...")
    active_sessions.clear()


# =========================
# NO duplicate feature engineering - ALL handled by model
# =========================

def prepare_user_data_for_model(user_dict: Dict[str, float]) -> Dict[str, float]:
    """
    Prepare user data for model prediction.
    Model handles all feature engineering internally.
    """
    # Just pass the data as-is - model will handle feature engineering
    return user_dict


# =========================
# Endpoints
# =========================

@app.get("/")
def home():
    """Health check endpoint"""
    return {
        "message": "Clinical Depression Screener API V13.0",
        "status": "running",
        "model_loaded": model is not None,
        "model_info": model.model_metadata if model else None
    }


@app.get("/start", response_model=StartResponse)
def start_assessment():
    """Start a new adaptive assessment session"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please train the model first.")
    
    # Create new session
    session_id = str(uuid.uuid4())
    state = AssessmentState(session_id)
    active_sessions[session_id] = state
    
    logger.info(f"New session started: {session_id}")
    
    # Get first question
    step_result = model.run_step(
        state.user_data,
        set(state.asked_questions),
        state.questions_history,
        state.entropy_history
    )
    
    if step_result['status'] == 'complete':
        state.assessment_complete = True
        state.final_result = step_result['result']
        return StartResponse(
            session_id=session_id,
            status='complete'
        )
    else:
        return StartResponse(
            session_id=session_id,
            status='continue',
            question=step_result['next_question'],
            question_text=step_result['question_text'],
            answer_options=step_result['answer_options']
        )


@app.post("/answer", response_model=NextQuestionResponse)
def submit_answer(request: AnswerRequest):
    """Submit an answer and get the next question"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if request.session_id not in active_sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    state = active_sessions[request.session_id]
    
    if state.assessment_complete:
        raise HTTPException(status_code=400, detail="Assessment already completed")
    
    logger.info(f"Session {request.session_id}: Answer {request.answer} for {request.question}")
    
    # Update state with answer - model handles everything
    state.user_data = model.update_state(state.user_data, request.question, request.answer)
    state.asked_questions.append(request.question)
    state.questions_history.append({
        'q': request.question,
        'a': request.answer,
        'a_text': model.answer_options.get(request.answer, "Unknown")
    })
    
    # Check safety
    risk, factors = model.check_safety(state.user_data)
    if risk >= 3:
        logger.warning(f"Session {request.session_id}: CRISIS detected - risk level {risk}")
        result = model.get_prediction(state.user_data)
        state.assessment_complete = True
        state.final_result = result
        del active_sessions[request.session_id]
        
        return NextQuestionResponse(
            status='complete',
            result=result
        )
    
    # Run next step
    step_result = model.run_step(
        state.user_data,
        set(state.asked_questions),
        state.questions_history,
        state.entropy_history
    )
    
    if step_result['status'] == 'complete':
        state.assessment_complete = True
        state.final_result = step_result['result']
        del active_sessions[request.session_id]
        
        return NextQuestionResponse(
            status='complete',
            result=step_result['result']
        )
    else:
        return NextQuestionResponse(
            status='continue',
            question=step_result['next_question'],
            question_text=step_result['question_text'],
            answer_options=step_result['answer_options']
        )


@app.post("/predict", response_model=PredictionResponse)
def predict_direct(data: UserInput):
    """
    Direct prediction without adaptive questioning.
    Model handles ALL feature engineering internally.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert to dict - model handles feature engineering
        user_dict = data.dict()
        
        # Get prediction from model
        result = model.get_prediction(user_dict)
        
        # Extract probabilities in correct order
        proba = [0.0, 0.0, 0.0]
        for label, prob in result['probabilities']:
            if label == "Not Depressed":
                proba[0] = prob
            elif label == "Mild":
                proba[1] = prob
            elif label == "Severe":
                proba[2] = prob
        
        return PredictionResponse(
            prediction=result['diagnosis'],
            probabilities=proba,
            confidence=result['confidence'],
            entropy=result['entropy'],
            uncertain=result['uncertain']
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")


@app.get("/session/{session_id}")
def get_session_state(session_id: str):
    """Get current session state (for debugging)"""
    if session_id not in active_sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    state = active_sessions[session_id]
    return {
        "session_id": session_id,
        "questions_answered": len(state.asked_questions),
        "assessment_complete": state.assessment_complete,
        "asked_questions": state.asked_questions,
        "entropy_history": list(state.entropy_history)
    }


@app.delete("/session/{session_id}")
def delete_session(session_id: str):
    """Delete a session"""
    if session_id in active_sessions:
        del active_sessions[session_id]
        logger.info(f"Session deleted: {session_id}")
        return {"message": "Session deleted"}
    raise HTTPException(status_code=404, detail="Session not found")


@app.get("/crisis-resources")
def get_crisis_resources():
    """Get local crisis resources"""
    if model:
        return model.get_local_crisis_resources()
    else:
        return {
            "Egyptian General Secretariat of Mental Health": "08008880700",
            "Hotline from mobile": "0220816831",
            "Emergency": "123"
        }


@app.get("/questions")
def get_all_questions():
    """Get all available questions"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    questions = []
    for q in model.assessment_questions:
        questions.append({
            "id": q,
            "text": model.questions_mapping.get(q, q),
            "domain": model.get_question_domain(q),
            "is_safety": q in model.safety_questions
        })
    
    return {"questions": questions, "total": len(questions)}


@app.get("/model-info")
def get_model_info():
    """Get model metadata"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return model.model_metadata


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
