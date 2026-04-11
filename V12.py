import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, balanced_accuracy_score
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.calibration import CalibratedClassifierCV
import lightgbm as lgb
import catboost as cb
from imblearn.combine import SMOTETomek
import warnings
from collections import deque, Counter
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os
import joblib
import time
import random
import shap

warnings.filterwarnings('ignore')


class ClinicalDepressionScreenerV12:
    """
    Version 12.2 - Adaptive Clinical Depression Screening System
    Features:
    - Balanced question selection (reduced FI dominance)
    - Top-K sampling for diversity
    - Enhanced domain diversity
    - Entropy-based stopping criteria
    - Probabilistic imputation
    - SHAP-based explainability
    """
    
    def __init__(self, df, use_ordinal=False, enable_shap=True, mode='clinical'):
        if df is None:
            raise ValueError("A dataset must be provided to train the model.")
    
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame.")
       
        self.df = df.copy() 
        self.models = {}
        self.voting_model = None
        self.feature_names = None
        self.class_names = None
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.questions_asked = set()
        self.diagnosis_history = deque(maxlen=5)
        self.confidence_history = deque(maxlen=5)
        self.value_distributions = {}
        self.model_metadata = {}
        self.training_date = None
        self.crisis_mode = False
        self.critical_question_shown = False
        self.X_train_original = None
        self.use_ordinal = use_ordinal
        self.enable_shap = enable_shap
        self.mode = mode
        
        # Adaptive weights - reduced FI dominance
        self.weights = {
            'ig': 0.60,      # Information Gain - increased
            'fi': 0.15,      # Feature Importance - reduced
            'uncertainty': 0.25  # Uncertainty - increased
        }
        
        # MCQ options mapping
        self.answer_options = {
            0: "Never",
            1: "Rarely", 
            2: "Sometimes",
            3: "Often",
            4: "Always"
        }
        
        self.answer_values = {
            "Never": 0,
            "Rarely": 1,
            "Sometimes": 2,
            "Often": 3,
            "Always": 4
        }
        
        if mode == 'fast':
            self.min_questions = 3
            self.required_domains = 1
            self.top_k = 2
        else:
            self.min_questions = 5
            self.required_domains = 2
            self.top_k = 3
        
        self._prediction_cache = {}
        self._ig_cache = {}
        
        self.severity_map = {
            'No Depression': 'Not Depressed',
            'Minimal Depression': 'Mild',
            'Mild Depression': 'Mild',
            'Moderate Depression': 'Severe',
            'Moderately Severe Depression': 'Severe',
            'Severe Depression': 'Severe'
        }
        
        self.ordinal_map = {
            'Not Depressed': 0,
            'Mild': 1,
            'Severe': 2
        }
        
        self.indirect_questions = [
            'Upset_Academic_Issues',
            'Unable_Control_Academic',
            'Nervous_Academic_Pressure',
            'Cannot_Cope_Academic_Tasks',
            'Confident_Handle_Problems',
            'Things_Going_Your_Way',
            'Control_Irritations',
            'Academic_Performance_Top',
            'Angered_Bad_Performance',
            'Academic_Difficulties_Piling',
            'Anxious_On_Edge',
            'Unable_Stop_Worrying',
            'Trouble_Relaxing',
            'Easily_Annoyed',
            'Worry_Too_Much',
            'Restless_Cannot_Sit',
            'Afraid_Something_Awful'
        ]
        
        # Shuffle questions initially for randomness
        self.assessment_questions = self.indirect_questions.copy()
        random.shuffle(self.assessment_questions)
        
        self.safety_questions = ['Self_Harm_Thoughts']
        self.high_priority_questions = ['Self_Harm_Thoughts', 'Nervous_Academic_Pressure']
        
        self.question_domains = {
            'academic_stress': [
                'Upset_Academic_Issues',
                'Unable_Control_Academic',
                'Cannot_Cope_Academic_Tasks',
                'Academic_Difficulties_Piling'
            ],
            'academic_performance': [
                'Confident_Handle_Problems',
                'Things_Going_Your_Way',
                'Control_Irritations',
                'Academic_Performance_Top',
                'Angered_Bad_Performance'
            ],
            'anxiety': [
                'Anxious_On_Edge',
                'Unable_Stop_Worrying',
                'Trouble_Relaxing',
                'Easily_Annoyed',
                'Worry_Too_Much',
                'Restless_Cannot_Sit',
                'Afraid_Something_Awful'
            ],
            'safety': ['Self_Harm_Thoughts']
        }
        
        self.questions_mapping = {
            'Upset_Academic_Issues': "How often do you feel upset by academic issues?",
            'Unable_Control_Academic': "How often do you feel unable to control academic affairs?",
            'Nervous_Academic_Pressure': "How often do you feel nervous due to academic pressure?",
            'Cannot_Cope_Academic_Tasks': "How often do you feel unable to cope with academic tasks?",
            'Confident_Handle_Problems': "How often do you feel confident handling problems?",
            'Things_Going_Your_Way': "How often do things go your way?",
            'Control_Irritations': "How often can you control irritations?",
            'Academic_Performance_Top': "How often is your academic performance top?",
            'Angered_Bad_Performance': "How often do you get angry about low grades?",
            'Academic_Difficulties_Piling': "How often do academic difficulties pile up?",
            'Anxious_On_Edge': "How often do you feel anxious or on edge?",
            'Unable_Stop_Worrying': "How often can't you stop worrying?",
            'Trouble_Relaxing': "How often do you have trouble relaxing?",
            'Easily_Annoyed': "How often are you easily annoyed?",
            'Worry_Too_Much': "How often do you worry too much?",
            'Restless_Cannot_Sit': "How often do you feel restless and unable to sit still?",
            'Afraid_Something_Awful': "How often do you feel afraid that something awful might happen?",
            'Self_Harm_Thoughts': "How often do you have thoughts of self-harm?"
        }
        
        self.recommendations = {
            "Not Depressed": "Your mental state appears healthy. Maintain good habits.",
            "Mild": "Mild symptoms detected. Consider self-care and monitoring.",
            "Severe": "SEVERE depression indicators. Immediate professional consultation strongly recommended.",
            "Uncertain": "Uncertain prediction. Please consider consulting a professional."
        }
    
    def engineer_features(self, df):
        """Feature engineering for depression screening"""
        df = df.copy()
        
        anxiety_cols = [
            'Anxious_On_Edge', 'Unable_Stop_Worrying', 'Trouble_Relaxing',
            'Easily_Annoyed', 'Worry_Too_Much', 'Restless_Cannot_Sit', 'Afraid_Something_Awful']
    
        available_anxiety = [c for c in anxiety_cols if c in df.columns]
        if len(available_anxiety) > 0:
            anxiety_data = df[available_anxiety]
            df['Anxiety_Mean'] = anxiety_data.mean(axis=1)
            df['Anxiety_Std'] = anxiety_data.std(axis=1).fillna(0)
            df['Anxiety_Max'] = anxiety_data.max(axis=1)

        stress_cols = [
            'Upset_Academic_Issues', 'Unable_Control_Academic', 'Cannot_Cope_Academic_Tasks',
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
    
    def prepare_data(self):
        """Prepare data for training"""
        df = self.df.copy()
        all_question_cols = self.indirect_questions + self.safety_questions
        for col in all_question_cols:
            if col in df.columns:
                df[col] = df[col].astype(float)
        
        df = self.engineer_features(df)
        
        features = []
        for feat in self.indirect_questions:
            if feat in df.columns:
                features.append(feat)
        
        advanced_features = [
            'Anxiety_Mean', 'Anxiety_Std', 'Anxiety_Max',
            'Stress_Mean', 'Stress_Max', 'Performance_Mean',
            'Risk_Index', 'Anxiety_Stress_Interaction', 'Stress_Performance_Gap'
        ]
        
        for feat in advanced_features:
            if feat in df.columns:
                features.append(feat)
        
        print(f"Total features: {len(features)}")
        
        X = df[features].copy()
        
        if 'Depression Label' in df.columns:
            y = df['Depression Label'].copy()
        elif 'Depression_Label' in df.columns:
            y = df['Depression_Label'].copy()
        else:
            print("Available columns:", list(df.columns))
            raise KeyError("Could not find depression label column")
        
        y = y.map(self.severity_map)
        
        if self.use_ordinal:
            y = y.map(self.ordinal_map)
            self.class_names = ['Not Depressed', 'Mild', 'Severe']
        else:
            self.class_names = sorted(y.unique())
        
        print(f"Target distribution: {Counter(y)}")
        
        self.feature_names = X.columns.tolist()
        self.X_train_original = X.copy()
        self.feature_means = X.mean().to_dict()
        
        return X, y
    
    def train(self, test_size=0.2, random_state=42):
        """Train the ensemble model"""
        X, y = self.prepare_data()
        if len(np.unique(y)) < 2:
            print("ERROR: Target has only one unique value!")
            return self
    
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y)
    
        print(f"\nTrain: {len(X_train)}, Test: {len(X_test)}")
        print(f"Test distribution: {Counter(y_test)}")

        if not self.use_ordinal:
            y_train_enc = self.label_encoder.fit_transform(y_train)
            y_test_enc = self.label_encoder.transform(y_test)
            n_classes = len(self.label_encoder.classes_)
        else:
            y_train_enc = y_train.values if hasattr(y_train, 'values') else y_train
            y_test_enc = y_test.values if hasattr(y_test, 'values') else y_test
            n_classes = 3

        print("\nScaling features...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        print("\nApplying SMOTETomek...")
        try:
            smote_tomek = SMOTETomek(random_state=random_state)
            X_train_res, y_train_res = smote_tomek.fit_resample(X_train_scaled, y_train_enc)
            print(f"After SMOTETomek: {len(X_train_res)} samples")
            print(f"Distribution: {Counter(y_train_res)}")
        except Exception as e:
            print(f"SMOTETomek failed: {e}")
            X_train_res, y_train_res = X_train_scaled, y_train_enc
            
        self.models = {}
    
        print("\nTraining LightGBM...")
        try:
            lgb_model = lgb.LGBMClassifier(
                objective='multiclass', num_class=n_classes,
                n_estimators=300, learning_rate=0.05, max_depth=6,
                random_state=random_state, verbose=-1)
            lgb_model.fit(X_train_res, y_train_res)
            self.models['lgb'] = lgb_model
            print("LightGBM completed")
        except Exception as e:
            print(f"LightGBM failed: {e}")
    
        print("\nTraining Random Forest...")
        try:
            rf_model = RandomForestClassifier(
                n_estimators=300, max_depth=8, random_state=random_state, n_jobs=-1)
            rf_model.fit(X_train_res, y_train_res)
            self.models['rf'] = rf_model
            print("Random Forest completed")
        except Exception as e:
            print(f"Random Forest failed: {e}")
    
        print("\nTraining CatBoost...")
        try:
            cb_model = cb.CatBoostClassifier(
                iterations=300, depth=6, learning_rate=0.05,
                loss_function='MultiClass', random_seed=random_state, verbose=False)
            cb_model.fit(X_train_res, y_train_res)
            self.models['cat'] = cb_model
            print("CatBoost completed")
        except Exception as e:
            print(f"CatBoost failed: {e}")

        print("\nCreating Voting Ensemble...")
        if len(self.models) > 1:
            self.voting_model = VotingClassifier(
                estimators=list(self.models.items()), voting='soft')
            self.voting_model.fit(X_train_res, y_train_res)
            base_model = self.voting_model
            print("Voting ensemble completed")
        else:
            print("Only one model available, skipping voting")
            base_model = list(self.models.values())[0]
    
        print("\nCalibrating model...")
        try:
            calibrated_model = CalibratedClassifierCV(base_model, method='sigmoid', cv=3)
            calibrated_model.fit(X_train_res, y_train_res)
            self.best_model = calibrated_model
            print("Calibration completed")
        except Exception as e:
            print(f"Calibration failed: {e}")
            self.best_model = base_model
    
        try:
            y_pred = self.best_model.predict(X_test_scaled)
            if not self.use_ordinal:
                y_pred_labels = self.label_encoder.inverse_transform(y_pred)
                y_test_labels = y_test
            else:
                inv_map = {v: k for k, v in self.ordinal_map.items()}
                y_pred_labels = [inv_map[p] for p in y_pred]
                y_test_labels = [inv_map[t] for t in y_test_enc]
    
            f1 = f1_score(y_test_labels, y_pred_labels, average='weighted')
            bal_acc = balanced_accuracy_score(y_test_labels, y_pred_labels)
            print(f"Weighted F1: {f1:.2%}")
            print(f"Balanced Accuracy: {bal_acc:.2%}")
        except Exception as e:
            print(f"Evaluation failed: {e}")

        if 'rf' in self.models:
            rf = self.models['rf']
            self.feature_importance = pd.Series(
                rf.feature_importances_, index=self.feature_names).sort_values(ascending=False)
            print("\nTop 15 Features:")
            for i, (feat, imp) in enumerate(self.feature_importance.head(15).items(), 1):
                print(f"{i}. {feat}: {imp:.2%}")

        self.training_date = datetime.now()
        self.model_metadata = {
            'version': '12.2',
            'f1_weighted': float(f1) if 'f1' in locals() else 0,
            'balanced_accuracy': float(bal_acc) if 'bal_acc' in locals() else 0,
            'n_features': len(self.feature_names),
            'classes': self.class_names,
            'use_ordinal': self.use_ordinal,
            'mode': self.mode,
            'min_questions': self.min_questions,
            'weights': self.weights
        }

        print("\nTraining completed successfully!")
        return self
    
    def calculate_uncertainty(self, proba):
        """Calculate normalized entropy as uncertainty measure"""
        entropy = -np.sum(proba * np.log2(proba + 1e-10))
        max_entropy = np.log2(len(proba))
        return entropy / max_entropy if max_entropy > 0 else 0
    
    def probabilistic_imputation(self, question):
        """Impute missing values using probability distribution from training data"""
        dist = self.get_real_distribution(question)
        values = list(dist.keys())
        probs = list(dist.values())
        if len(values) > 0 and sum(probs) > 0:
            return np.random.choice(values, p=probs)
        return 2
    
    def predict_proba(self, user_data):
        """Predict class probabilities with caching and probabilistic imputation"""
        try:
            cache_key = tuple(sorted(user_data.items()))
            if cache_key in self._prediction_cache:
                return self._prediction_cache[cache_key]
            
            X_df = pd.DataFrame([user_data])
            X_df = self.engineer_features(X_df)
            
            for col in self.feature_names:
                if col not in X_df.columns:
                    if col in self.indirect_questions:
                        X_df[col] = self.probabilistic_imputation(col)
                    elif hasattr(self, 'feature_means') and col in self.feature_means:
                        X_df[col] = self.feature_means[col]
                    else:
                        X_df[col] = 0
                else:
                    X_df[col] = X_df[col].fillna(0)

            X = X_df[self.feature_names]
            X_scaled = self.scaler.transform(X)
            proba = self.best_model.predict_proba(X_scaled)[0]
            
            self._prediction_cache[cache_key] = proba
            return proba
    
        except Exception as e:
            print(f"Prediction error: {e}")
            return np.ones(len(self.class_names)) / len(self.class_names)
    
    def predict_with_confidence(self, user_data):
        """Predict with confidence score and margin calculation"""
        try:
            proba = self.predict_proba(user_data)
            if proba is None or len(proba) == 0:
                raise ValueError("Invalid probability output")
    
            pred_idx = int(np.argmax(proba))
            if self.use_ordinal:
                inv_ordinal = {v: k for k, v in self.ordinal_map.items()}
                prediction = inv_ordinal.get(pred_idx, "Unknown")
            else:
                prediction = self.label_encoder.inverse_transform([pred_idx])[0]
            
            sorted_probs = np.sort(proba)[::-1]
            top1 = float(sorted_probs[0])
            top2 = float(sorted_probs[1]) if len(sorted_probs) > 1 else 0.0
            margin = top1 - top2
            confidence = top1 * (0.85 if margin < 0.15 else 1.0)
    
            if margin < 0.15:
                prediction = f"Uncertain ({prediction})"
            
            all_probs = []
            sorted_indices = np.argsort(proba)[::-1]
            if self.use_ordinal:
                inv_ordinal = {v: k for k, v in self.ordinal_map.items()}
                for i in sorted_indices:
                    label = inv_ordinal.get(i, f"Class_{i}")
                    all_probs.append((label, float(proba[i])))
            else:
                for i in sorted_indices:
                    label = self.label_encoder.inverse_transform([i])[0]
                    all_probs.append((label, float(proba[i])))
            
            margin_info = {
                "margin": float(margin),
                "top1_prob": float(top1),
                "top2_prob": float(top2),
                "uncertain": margin < 0.15
            }
            return prediction, confidence, all_probs, margin_info
            
        except Exception as e:
            print(f"Prediction with confidence error: {e}")
            fallback = [1.0 / len(self.class_names)] * len(self.class_names)
            return (
                "Uncertain", 0.5,
                list(zip(self.class_names, fallback)),
                {"margin": 0.0, "top1_prob": 0.5, "top2_prob": 0.5, "uncertain": True}
            )
    
    def get_real_distribution(self, question):
        """Get real answer distribution from training data"""
        try:
            if question in self.value_distributions:
                return self.value_distributions[question]

            if not hasattr(self, 'X_train_original'):
                return {0: 0.2, 1: 0.2, 2: 0.2, 3: 0.2, 4: 0.2}
    
            if question not in self.X_train_original.columns:
                return {0: 0.2, 1: 0.2, 2: 0.2, 3: 0.2, 4: 0.2}
    
            values = self.X_train_original[question].dropna()
            if len(values) == 0:
                return {0: 0.2, 1: 0.2, 2: 0.2, 3: 0.2, 4: 0.2}
            
            value_counts = values.value_counts(normalize=True)
            dist = {int(k): float(v) for k, v in value_counts.items()}
            total = sum(dist.values())
            if total > 0:
                dist = {k: v / total for k, v in dist.items()}
    
            self.value_distributions[question] = dist
            return dist
        except Exception as e:
            print(f"Distribution error for {question}: {e}")
            return {0: 0.2, 1: 0.2, 2: 0.2, 3: 0.2, 4: 0.2}
    
    def estimate_question_utility(self, question, user_data, asked_questions):
        """
        Estimate question utility by combining:
        - Information Gain (IG)
        - Feature Importance (FI)
        - Model Uncertainty
        - Domain diversity penalty
        """
        try:
            ig_key = (question, tuple(sorted(user_data.items())))
            if ig_key in self._ig_cache:
                ig = self._ig_cache[ig_key]
            else:
                current_proba = self.predict_proba(user_data)
                current_entropy = -np.sum(current_proba * np.log2(current_proba + 1e-10))
                dist = self.get_real_distribution(question)
                expected_entropy = 0.0
                base_data = user_data.copy()
                
                for value, prob in dist.items():
                    temp_data = base_data.copy()
                    temp_data[question] = value
                    new_proba = self.predict_proba(temp_data)
                    if new_proba is None or len(new_proba) == 0:
                        new_entropy = current_entropy
                    else:
                        new_entropy = -np.sum(new_proba * np.log2(new_proba + 1e-10))
                    expected_entropy += prob * new_entropy
                
                ig = current_entropy - expected_entropy
                ig = float(max(0.0, ig))
                self._ig_cache[ig_key] = ig
            
            # Get feature importance (normalized)
            fi = self.feature_importance.get(question, 0) if hasattr(self, 'feature_importance') else 0
            
            # Calculate current uncertainty
            current_proba = self.predict_proba(user_data)
            uncertainty = self.calculate_uncertainty(current_proba)
            
            # Domain diversity penalty (encourage exploring new domains)
            domain = self.get_question_domain(question)
            domain_count = sum(1 for q in asked_questions if self.get_question_domain(q) == domain)
            diversity_penalty = 1 / (1 + domain_count * 0.4)
            
            # Calculate utility with balanced weights
            utility = (self.weights['ig'] * ig) + (self.weights['fi'] * fi) + (self.weights['uncertainty'] * uncertainty)
            utility *= diversity_penalty
            
            # Priority boost for safety questions
            if question in self.high_priority_questions:
                utility *= 1.5
            
            return utility
            
        except Exception as e:
            print(f"Utility estimation error: {e}")
            return 0.01
    
    def get_question_domain(self, question):
        """Get the psychological domain of a question"""
        try:
            for domain, questions in self.question_domains.items():
                if question in questions:
                    return domain
            return 'other'
        except:
            return 'other'
    
    def get_covered_domains(self, questions_history):
        """Get the set of domains covered in the questions history"""
        covered = set()
        for q in questions_history:
            if isinstance(q, dict):
                covered.add(self.get_question_domain(q.get('q', '')))
            else:
                covered.add(self.get_question_domain(q))
        return covered
    
    def get_next_question(self, user_data, asked_questions, history):
        """
        Select the next question using adaptive selection with Top-K sampling
        """
        try:
            # Safety override
            if (not getattr(self, 'critical_question_shown', False) and len(history) >= 3):
                for q in self.safety_questions:
                    if q not in asked_questions:
                        self.critical_question_shown = True
                        return q
            
            # Build candidates with utility scores
            candidates = []
            for q in self.assessment_questions:
                if q in asked_questions:
                    continue
                utility = self.estimate_question_utility(q, user_data, asked_questions)
                candidates.append((q, utility))
            
            if not candidates:
                return None
            
            # Sort by utility and select from top-K for diversity
            candidates.sort(key=lambda x: x[1], reverse=True)
            
            # Top-K sampling (choose randomly from best K questions)
            k = min(self.top_k, len(candidates))
            top_k_candidates = candidates[:k]
            
            # Add small randomness for exploration
            selected_question = random.choice(top_k_candidates)[0]
            
            return selected_question
    
        except Exception as e:
            print(f"Next question error: {e}")
            return None
    
    def should_stop(self, user_data, questions_history):
        """
        Enhanced stopping criteria with minimum questions and domain coverage
        """
        try:
            MAX_QUESTIONS = 8
            
            if len(questions_history) < self.min_questions:
                return False
            
            if len(questions_history) >= MAX_QUESTIONS:
                return True
            
            proba = self.predict_proba(user_data)
            normalized_entropy = self.calculate_uncertainty(proba)
            confidence = np.max(proba)
            
            covered_domains = self.get_covered_domains(questions_history)
            domains_covered = len(covered_domains)
            
            # More flexible stopping criteria
            if (normalized_entropy < 0.30 and 
                confidence >= 0.85 and 
                domains_covered >= self.required_domains):
                return True
            
            if len(questions_history) >= 6:
                if normalized_entropy < 0.45 and confidence >= 0.80:
                    return True
            
            prediction, conf, _, margin_info = self.predict_with_confidence(user_data)
            self.diagnosis_history.append(prediction)
            self.confidence_history.append(conf)
            
            if len(self.diagnosis_history) >= 3:
                stable = len(set(self.diagnosis_history[-3:])) == 1
                if stable and confidence >= 0.80 and margin_info['margin'] >= 0.25:
                    return True
            
            return False
            
        except Exception as e:
            print(f"Stop condition error: {e}")
            return False
    
    def explain_prediction(self, user_data, top_n=3):
        """Explain prediction using SHAP values"""
        if not self.enable_shap or 'rf' not in self.models:
            return []
        
        try:
            X_df = pd.DataFrame([user_data])
            X_df = self.engineer_features(X_df)
            for col in self.feature_names:
                if col not in X_df.columns:
                    if col in self.indirect_questions:
                        X_df[col] = self.probabilistic_imputation(col)
                    else:
                        X_df[col] = self.feature_means.get(col, 0)
            
            X = X_df[self.feature_names]
            X_scaled = self.scaler.transform(X)
            
            explainer = shap.TreeExplainer(self.models['rf'])
            shap_values = explainer.shap_values(X_scaled)
            
            if isinstance(shap_values, list):
                mean_shap = np.abs(shap_values).mean(axis=0).mean(axis=1)
            else:
                mean_shap = np.abs(shap_values).mean(axis=0)
            
            top_indices = np.argsort(mean_shap)[-top_n:][::-1]
            
            explanation = []
            for idx in top_indices:
                if idx < len(self.feature_names):
                    feature = self.feature_names[idx]
                    value = X.iloc[0][idx] if idx < len(X.columns) else 0
                    importance = mean_shap[idx] if idx < len(mean_shap) else 0
                    if feature in user_data:
                        explanation.append({
                            'feature': feature,
                            'value': user_data[feature],
                            'importance': float(importance)
                        })
            return explanation
        except Exception as e:
            print(f"Explanation error: {e}")
            return []
    
    def get_local_crisis_resources(self):
        """Get local crisis resources for Egypt"""
        return {
            "Egyptian General Secretariat of Mental Health": "08008880700",
            "Hotline from mobile": "0220816831",
            "Emergency": "123"
        }
    
    def check_safety(self, answers):
        """Check for safety concerns and risk levels"""
        try:
            risk = 0
            factors = []
    
            self_harm = answers.get('Self_Harm_Thoughts', 0)
            if self_harm >= 4:
                risk = 3
                factors.append("Severe self-harm ideation")
            elif self_harm >= 3:
                risk = max(risk, 2)
                factors.append("High self-harm ideation")
            elif self_harm >= 2:
                risk = max(risk, 1)
                factors.append("Mild self-harm ideation")
    
            distress_score = 0
            distress_count = 0
            for q, v in answers.items():
                if q == 'Self_Harm_Thoughts':
                    continue
                if v >= 4:
                    distress_score += 2
                    distress_count += 1
                elif v >= 3:
                    distress_score += 1
                    distress_count += 1
    
            if distress_count >= 5 or distress_score >= 6:
                risk = max(risk, 2)
                factors.append("High overall distress level")
    
            self.crisis_mode = (risk >= 3)
            return risk, factors
        except Exception as e:
            print(f"Safety check error: {e}")
            return 0, []
    
    def get_clinical_recommendation(self, questions_count, confidence, entropy):
        """Generate clinical recommendation based on assessment quality"""
        if questions_count < 5:
            return {
                'level': 'Screening',
                'message': 'This was a brief screening (fewer than 5 questions). For clinical decisions, a full assessment is recommended.',
                'action': 'Consider follow-up with PHQ-9 or clinical interview'
            }
        elif entropy > 0.5:
            return {
                'level': 'Inconclusive',
                'message': 'The assessment showed high uncertainty. Results should be interpreted with caution.',
                'action': 'Repeat assessment or consult a specialist'
            }
        elif confidence < 0.7:
            return {
                'level': 'Low Confidence',
                'message': f'The model confidence is only {confidence:.1%}.',
                'action': 'Clinical validation recommended'
            }
        else:
            return {
                'level': 'Reliable',
                'message': 'The assessment met clinical quality standards.',
                'action': 'Results can be used to guide clinical decision-making'
            }
    
    def print_safety_alert(self, risk, factors):
        """Print safety alert with local resources"""
        print("\n" + "=" * 70)
        
        if risk >= 3:
            print("CRITICAL RISK ALERT")
            print("Immediate intervention strongly recommended")
        elif risk >= 2:
            print("HIGH DISTRESS ALERT")
            print("Professional mental health support is advised")
        else:
            print("MODERATE CONCERN")
    
        if factors:
            print("\nDetected Factors:")
            for f in factors:
                print(f" - {f}")
    
        print("\nCrisis Resources (Egypt):")
        resources = self.get_local_crisis_resources()
        for name, number in resources.items():
            print(f"  {name}: {number}")
        print("  Seek immediate help if symptoms worsen")
    
    def interactive_assessment(self):
        """Interactive assessment with adaptive question selection"""
        print("\n" + "=" * 80)
        print("CLINICAL DEPRESSION SCREENER - V12.2 (Adaptive)")
        print(f"Mode: {'FAST (Screening)' if self.mode == 'fast' else 'CLINICAL (Diagnostic)'}")
        print(f"Selection: Adaptive (IG:{self.weights['ig']:.0%} + FI:{self.weights['fi']:.0%} + Uncertainty:{self.weights['uncertainty']:.0%})")
        print("=" * 80)
        
        self.questions_asked = set()
        self.diagnosis_history.clear()
        self.confidence_history.clear()
        self.crisis_mode = False
        self.critical_question_shown = False
        self._prediction_cache.clear()
        self._ig_cache.clear()
        start_time = time.time()
        
        user_data = {}
        history = []
        answers = {}
        safety_triggered = False
        
        print("\n")
        
        while not self.crisis_mode:
            if self.should_stop(user_data, history):
                break
            
            next_q = self.get_next_question(user_data, self.questions_asked, history)
            if next_q is None:
                break
            
            # Display question only
            print(self.questions_mapping.get(next_q, next_q))
            
            # Display MCQ options
            print("\nOptions:")
            for value, text in self.answer_options.items():
                print(f"  {value}. {text}")
            
            if next_q in self.safety_questions:
                print("\n[SAFETY QUESTION - Please answer honestly]")
            
            # Get MCQ input
            while True:
                try:
                    print("\nEnter your answer (0-4): ", end="")
                    ans_input = input().strip()
                    ans_int = int(ans_input)
                    if 0 <= ans_int <= 4:
                        ans_value = ans_int
                        ans_text = self.answer_options[ans_int]
                        break
                    else:
                        print("Please enter a number between 0 and 4")
                except ValueError:
                    print("Invalid input. Please enter a number (0-4)")
                except:
                    print("Invalid input. Please enter a number (0-4)")
            
            # Store both numeric and text values
            user_data[next_q] = ans_value
            answers[next_q] = ans_value
            self.questions_asked.add(next_q)
            history.append({'q': next_q, 'a': ans_value, 'a_text': ans_text})
            
            risk, factors = self.check_safety(answers)
            if risk >= 3:
                self.print_safety_alert(risk, factors)
                safety_triggered = True
                break
            elif risk >= 2 and len(history) >= 3:
                print("\n[Note: Some concerns detected]\n")
        
        print("\n" + "=" * 80)
        print("FINAL DIAGNOSIS")
        print("=" * 80)
        
        pred, conf, probs, margin_info = self.predict_with_confidence(user_data)
        total_time = time.time() - start_time
        
        print(f"\nDiagnosis: {pred}")
        print(f"Confidence: {conf:.1%}")
        
        proba = self.predict_proba(user_data)
        entropy = self.calculate_uncertainty(proba)
        
        if margin_info['uncertain']:
            print(f"Uncertain prediction - margin below 15%")
        print(f"Questions answered: {len(history)}")
        
        print("\nProbabilities:")
        for d, p in probs[:3]:
            if p > 0.01:
                bar = "#" * int(p * 20)
                print(f"  {d}: {bar} {p:.1%}")
        
        recommendation_key = pred.split('(')[-1].strip(')') if 'Uncertain' in pred else pred
        print(f"\n{self.recommendations.get(recommendation_key, 'Please consult a professional.')}")
        
        if safety_triggered:
            print("\n" + "!" * 80)
            print("IMPORTANT: The assessment was stopped due to safety concerns.")
            print("Please seek professional mental health support immediately.")
            resources = self.get_local_crisis_resources()
            for name, number in resources.items():
                print(f"  {name}: {number}")
            print("!" * 80)
        
        return {
            'diagnosis': pred,
            'confidence': conf,
            'margin': margin_info['margin'],
            'entropy': float(entropy),
            'uncertain': margin_info['uncertain'],
            'questions': len(history),
            'time': total_time,
            'crisis': self.crisis_mode,
            'probabilities': probs,
            'safety_triggered': safety_triggered,
            'answers': history
        }
    
    def save_model(self, path='models/'):
        """Save the trained model to disk"""
        try:
            if not os.path.exists(path):
                os.makedirs(path)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            suffix = "ordinal" if self.use_ordinal else "multiclass"
            model_path = f"{path}/depression_v12_adaptive_{suffix}_{self.mode}_{timestamp}.joblib"
            
            save_data = {
                'version': '12.2',
                'best_model': self.best_model,
                'voting_model': self.voting_model,
                'models': self.models,
                'label_encoder': self.label_encoder,
                'scaler': self.scaler,
                'feature_names': self.feature_names,
                'class_names': self.class_names,
                'feature_importance': self.feature_importance.to_dict() if hasattr(self, 'feature_importance') else {},
                'model_metadata': self.model_metadata,
                'questions_mapping': self.questions_mapping,
                'indirect_questions': self.indirect_questions,
                'safety_questions': self.safety_questions,
                'recommendations': self.recommendations,
                'value_distributions': self.value_distributions,
                'use_ordinal': self.use_ordinal,
                'ordinal_map': getattr(self, 'ordinal_map', None),
                'feature_means': getattr(self, 'feature_means', {}),
                'mode': self.mode,
                'min_questions': self.min_questions,
                'required_domains': self.required_domains,
                'weights': self.weights,
                'top_k': self.top_k,
                'answer_options': self.answer_options,
                'answer_values': self.answer_values
            }
            
            joblib.dump(self, model_path)
            print(f"Model saved: {model_path}")
            return model_path
            
        except Exception as e:
            print(f"Error saving model: {e}")
            return None
    
    def load_model(self, path):
        """Load a trained model from disk"""
        print(f"Loading model: {path}")
        data = joblib.load(path)
        
        self.best_model = data['best_model']
        self.voting_model = data.get('voting_model')
        self.models = data.get('models', {})
        self.label_encoder = data['label_encoder']
        self.scaler = data['scaler']
        self.feature_names = data['feature_names']
        self.class_names = data['class_names']
        self.feature_importance = pd.Series(data['feature_importance']) if data['feature_importance'] else None
        self.model_metadata = data['model_metadata']
        self.questions_mapping = data['questions_mapping']
        self.indirect_questions = data['indirect_questions']
        self.safety_questions = data['safety_questions']
        self.recommendations = data['recommendations']
        self.value_distributions = data.get('value_distributions', {})
        self.use_ordinal = data.get('use_ordinal', False)
        self.ordinal_map = data.get('ordinal_map', None)
        self.feature_means = data.get('feature_means', {})
        self.mode = data.get('mode', 'clinical')
        self.min_questions = data.get('min_questions', 5)
        self.required_domains = data.get('required_domains', 2)
        self.weights = data.get('weights', {'ig': 0.60, 'fi': 0.15, 'uncertainty': 0.25})
        self.top_k = data.get('top_k', 3)
        self.answer_options = data.get('answer_options', {0: "Never", 1: "Rarely", 2: "Sometimes", 3: "Often", 4: "Always"})
        self.answer_values = data.get('answer_values', {"Never": 0, "Rarely": 1, "Sometimes": 2, "Often": 3, "Always": 4})
        
        # Reshuffle questions for randomness
        self.assessment_questions = self.indirect_questions.copy()
        random.shuffle(self.assessment_questions)
        
        print("Model loaded successfully")
        return self


def main():
    print("=" * 80)
    print("CLINICAL DEPRESSION SCREENER V12.2 (Adaptive)")
    print("Adaptive Assessment with Balanced Selection + Top-K Sampling")
    print("=" * 80)
    
    try:
        df = pd.read_csv('Merged_Surveyyy.csv')
        print(f"Data loaded: {len(df)} samples")
    except Exception as e:
        print(f"Error loading data: {e}")
        return None, None
    
    print("\n" + "=" * 80)
    print("TRAINING WITH ORDINAL CLASSIFICATION")
    print("=" * 80)
    
    try:
        screener = ClinicalDepressionScreenerV12(df, use_ordinal=True, enable_shap=False, mode='clinical')
        screener.train()
        screener.save_model()
        
        result = screener.interactive_assessment()
        
        if result:
            print(f"\nSUMMARY")
            print(f"  Diagnosis: {result['diagnosis']}")
            print(f"  Confidence: {result['confidence']:.1%}")
            print(f"  Questions asked: {result['questions']}")
            if result['uncertain']:
                print("  Uncertain prediction - professional consultation recommended")
            if result.get('safety_triggered', False):
                print("  Safety concerns were detected during the assessment.")
        
        return screener, result
        
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()
        return None, None


if __name__ == "__main__":
    screener, result = main()