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
import sys
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="EaseUp Mental Health API",
    description="3-Dimensional Mental Health Assessment: Depression, Anxiety, and Stress Scores",
    version="2.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

sys.path.append(os.path.dirname(__file__))

class AssessmentState:
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.user_data: Dict[str, float] = {}
        self.asked_questions: List[str] = []
        self.questions_history: List[Dict] = []
        self.entropy_history: deque = deque(maxlen=10)
        self.assessment_complete: bool = False
        self.final_scores: Optional[Dict] = None

class UserInput(BaseModel):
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
    session_id: str
    question: str
    answer: int = Field(..., ge=0, le=4)

class StartResponse(BaseModel):
    session_id: str
    status: str
    question: Optional[str] = None
    question_text: Optional[str] = None
    answer_options: Optional[Dict[int, str]] = None

class NextQuestionResponse(BaseModel):
    status: str
    question: Optional[str] = None
    question_text: Optional[str] = None
    answer_options: Optional[Dict[int, str]] = None
    result: Optional[Dict[str, Any]] = None

class PredictionResponse(BaseModel):
    depression_score: float
    anxiety_score: float
    stress_score: float
    anxiety_stress_gap: float
    overall_risk_score: float
    severity_level: str
    diagnosis: str
    confidence: float
    uncertain: bool

print("=" * 80)
print("LOADING EASEUP MENTAL HEALTH API V2.0")
print("=" * 80)

ModelClass = None
for module_name in ['V14', 'ClinicalDepressionScreenerV14', 'model_v14_production']:
    try:
        module = __import__(module_name)
        if hasattr(module, 'ExtendedDepressionScreener'):
            ModelClass = getattr(module, 'ExtendedDepressionScreener')
            print(f"Imported ExtendedDepressionScreener from {module_name}.py")
            break
        elif hasattr(module, 'ClinicalDepressionScreenerV14'):
            ModelClass = getattr(module, 'ClinicalDepressionScreenerV14')
            print(f"Imported ClinicalDepressionScreenerV14 from {module_name}.py")
            break
    except ImportError:
        continue

if ModelClass is None:
    raise ImportError("Could not find ExtendedDepressionScreener or ClinicalDepressionScreenerV14 class")

model = None
model_paths = [
    "models/depression_v14_ordinal_clinical.joblib",
    "./models/depression_v14_ordinal_clinical.joblib",
    "D:/FCIS/3rd/2nd term/SW2/EaseUp/models/Survey Model/models/depression_v14_ordinal_clinical.joblib",
]

for model_path in model_paths:
    if os.path.exists(model_path):
        try:
            model = ModelClass()
            model.load_model(model_path)
            print(f"Model loaded successfully from {model_path}")
            if hasattr(model, 'model_metadata'):
                print(f"Model version: {model.model_metadata.get('version', 'unknown')}")
            print(f"Features: {len(model.feature_names) if hasattr(model, 'feature_names') else 'N/A'}")
            print(f"Classes: {model.class_names if hasattr(model, 'class_names') else 'N/A'}")
            break
        except Exception as e:
            print(f"Error loading from {model_path}: {e}")
            continue

if model is None:
    print("WARNING: No model found. API will run in fallback mode.")
    print("Please train the model first using: python V14.py")

active_sessions: Dict[str, AssessmentState] = {}

@app.on_event("shutdown")
def shutdown_event():
    logger.info("Shutting down API server...")
    active_sessions.clear()

@app.get("/")
def home():
    return {
        "message": "EaseUp Mental Health API",
        "version": "2.0",
        "status": "running",
        "model_loaded": model is not None,
        "endpoints": ["/predict", "/start", "/answer", "/crisis-resources", "/questions", "/docs"],
        "model_info": model.model_metadata if model and hasattr(model, 'model_metadata') else None
    }

@app.get("/start", response_model=StartResponse)
def start_assessment():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please train the model first.")
    
    session_id = str(uuid.uuid4())
    state = AssessmentState(session_id)
    active_sessions[session_id] = state
    
    logger.info(f"New session started: {session_id}")
    
    step_result = model.run_step(
        state.user_data,
        set(state.asked_questions),
        state.questions_history,
        state.entropy_history
    )
    
    if step_result['status'] == 'complete':
        state.assessment_complete = True
        if hasattr(model, 'get_extended_scores'):
            state.final_scores = model.get_extended_scores(state.user_data)
        else:
            state.final_scores = step_result['result']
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
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if request.session_id not in active_sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    state = active_sessions[request.session_id]
    
    if state.assessment_complete:
        raise HTTPException(status_code=400, detail="Assessment already completed")
    
    logger.info(f"Session {request.session_id}: Answer {request.answer} for {request.question}")
    
    state.user_data = model.update_state(state.user_data, request.question, request.answer)
    state.asked_questions.append(request.question)
    state.questions_history.append({
        'q': request.question,
        'a': request.answer,
        'a_text': model.answer_options.get(request.answer, "Unknown")
    })
    
    risk, factors = model.check_safety(state.user_data)
    if risk >= 3:
        logger.warning(f"Session {request.session_id}: CRISIS detected - risk level {risk}")
        if hasattr(model, 'get_extended_scores'):
            scores = model.get_extended_scores(state.user_data)
            result = scores
        else:
            result = model.get_prediction(state.user_data)
        state.assessment_complete = True
        state.final_scores = result
        del active_sessions[request.session_id]
        
        return NextQuestionResponse(
            status='complete',
            result=result
        )
    
    step_result = model.run_step(
        state.user_data,
        set(state.asked_questions),
        state.questions_history,
        state.entropy_history
    )
    
    if step_result['status'] == 'complete':
        state.assessment_complete = True
        if hasattr(model, 'get_extended_scores'):
            scores = model.get_extended_scores(state.user_data)
            state.final_scores = scores
            result = scores
        else:
            result = step_result['result']
        del active_sessions[request.session_id]
        
        return NextQuestionResponse(
            status='complete',
            result=result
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
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        user_dict = data.dict()
        
        if hasattr(model, 'get_extended_scores'):
            scores = model.get_extended_scores(user_dict)
            return PredictionResponse(
                depression_score=scores['depression_score'],
                anxiety_score=scores['anxiety_score'],
                stress_score=scores['stress_score'],
                anxiety_stress_gap=scores['anxiety_stress_gap'],
                overall_risk_score=scores['overall_risk_score'],
                severity_level=scores['severity_level'],
                diagnosis=scores['diagnosis'],
                confidence=scores['confidence'],
                uncertain=scores['uncertain']
            )
        else:
            result = model.get_prediction(user_dict)
            proba = [0.0, 0.0, 0.0]
            for label, prob in result['probabilities']:
                if label == "Not Depressed":
                    proba[0] = prob
                elif label == "Mild":
                    proba[1] = prob
                elif label == "Severe":
                    proba[2] = prob
            
            depression_score = max(proba) * 100
            
            return PredictionResponse(
                depression_score=depression_score,
                anxiety_score=50.0,
                stress_score=50.0,
                anxiety_stress_gap=0.0,
                overall_risk_score=depression_score,
                severity_level="Mild" if depression_score >= 40 else "Minimal",
                diagnosis=result['diagnosis'],
                confidence=result['confidence'],
                uncertain=result['uncertain']
            )
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")

@app.get("/scores")
def get_scores_direct():
    return {
        "available_scores": ["depression_score", "anxiety_score", "stress_score"],
        "description": "Use POST /predict with full user data to get 3-dimensional scores"
    }

@app.get("/session/{session_id}")
def get_session_state(session_id: str):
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
    if session_id in active_sessions:
        del active_sessions[session_id]
        logger.info(f"Session deleted: {session_id}")
        return {"message": "Session deleted"}
    raise HTTPException(status_code=404, detail="Session not found")

@app.get("/crisis-resources")
def get_crisis_resources():
    if model and hasattr(model, 'get_local_crisis_resources'):
        return model.get_local_crisis_resources()
    else:
        return {
            "Egyptian General Secretariat of Mental Health": "08008880700",
            "Hotline from mobile": "0220816831",
            "Emergency": "123"
        }

@app.get("/questions")
def get_all_questions():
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
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return model.model_metadata if hasattr(model, 'model_metadata') else {"version": "unknown"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")