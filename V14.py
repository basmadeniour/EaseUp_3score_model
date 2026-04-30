import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, balanced_accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
import lightgbm as lgb
import catboost as cb
from imblearn.combine import SMOTETomek
from imblearn.pipeline import Pipeline as ImbPipeline
import warnings
from collections import deque, Counter
from datetime import datetime
import os
import joblib
import hashlib
import random
from typing import Dict, List, Tuple, Optional, Any

warnings.filterwarnings('ignore')


class ClinicalDepressionScreenerV14:
    """
    Version 14.0 - Production-Ready Clinical Depression Screening
    Fixed: No data leakage, proper pipeline, correct evaluation
    """
    
    def __init__(self, df=None, use_ordinal=False, enable_shap=False, mode='clinical'):
        self.df = df.copy() if df is not None else None
        self.pipeline = None
        self.feature_names = None
        self.class_names = None
        self.label_encoder = LabelEncoder()
        self.value_distributions = {}
        self.model_metadata = {}
        self.training_date = None
        self.use_ordinal = use_ordinal
        self.enable_shap = enable_shap
        self.mode = mode
        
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
            self.entropy_threshold = 0.45
        else:
            self.min_questions = 5
            self.required_domains = 2
            self.entropy_threshold = 0.35
        
        self._prediction_cache = {}
        self._ig_cache = {}
        self._max_cache_size = 1000
        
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
    
    def get_question_domain(self, question: str) -> str:
        for domain, questions in self.question_domains.items():
            if question in questions:
                return domain
        return 'other'
    
    def _get_cache_key(self, user_data: Dict) -> str:
        clean_data = {}
        for k, v in sorted(user_data.items()):
            if isinstance(v, (np.integer, np.floating)):
                clean_data[k] = float(v) if isinstance(v, np.floating) else int(v)
            else:
                clean_data[k] = v
        return hashlib.md5(str(clean_data).encode()).hexdigest()
    
    def engineer_features(self, df):
        df = df.copy()
        
        anxiety_cols = [
            'Anxious_On_Edge', 'Unable_Stop_Worrying', 'Trouble_Relaxing',
            'Easily_Annoyed', 'Worry_Too_Much', 'Restless_Cannot_Sit', 'Afraid_Something_Awful']
    
        available_anxiety = [c for c in anxiety_cols if c in df.columns]
        if len(available_anxiety) > 0:
            anxiety_data = df[available_anxiety]
            df['Anxiety_Mean'] = anxiety_data.mean(axis=1)
            df['Anxiety_Std'] = anxiety_data.std(axis=1)
            df['Anxiety_Max'] = anxiety_data.max(axis=1)
        else:
            df['Anxiety_Mean'] = np.nan
            df['Anxiety_Std'] = np.nan
            df['Anxiety_Max'] = np.nan

        stress_cols = [
            'Upset_Academic_Issues', 'Unable_Control_Academic', 'Cannot_Cope_Academic_Tasks',
            'Academic_Difficulties_Piling', 'Angered_Bad_Performance']
    
        available_stress = [c for c in stress_cols if c in df.columns]
        if len(available_stress) > 0:
            stress_data = df[available_stress]
            df['Stress_Mean'] = stress_data.mean(axis=1)
            df['Stress_Max'] = stress_data.max(axis=1)
        else:
            df['Stress_Mean'] = np.nan
            df['Stress_Max'] = np.nan

        perf_cols = ['Confident_Handle_Problems', 'Things_Going_Your_Way', 
                     'Control_Irritations', 'Academic_Performance_Top']
    
        available_perf = [c for c in perf_cols if c in df.columns]
        if len(available_perf) > 0:
            perf_data = df[available_perf]
            df['Performance_Mean'] = perf_data.mean(axis=1)
        else:
            df['Performance_Mean'] = np.nan

        if 'Anxiety_Mean' in df.columns and 'Stress_Mean' in df.columns:
            df['Risk_Index'] = (df['Anxiety_Mean'].fillna(0) + df['Stress_Mean'].fillna(0)) / 2
        else:
            df['Risk_Index'] = 0
    
        df['Anxiety_Stress_Interaction'] = df['Anxiety_Mean'].fillna(0) * df['Stress_Mean'].fillna(0)
        df['Stress_Performance_Gap'] = df['Stress_Mean'].fillna(0) - df['Performance_Mean'].fillna(0)
    
        for col in df.select_dtypes(include=['number']).columns:
            df[col] = df[col].fillna(df[col].median())
    
        return df
    
    def prepare_data(self):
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
        self.feature_medians = X.median().to_dict()
        self.feature_modes = X.mode().iloc[0].to_dict()
        
        return X, y
    
    def train(self, test_size=0.2, random_state=42):
        X, y = self.prepare_data()
        if len(np.unique(y)) < 2:
            print("ERROR: Target has only one unique value!")
            return self
    
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y)
    
        print(f"\nTrain: {len(X_train)}, Test: {len(X_test)}")

        if not self.use_ordinal:
            y_train_enc = self.label_encoder.fit_transform(y_train)
            y_test_enc = self.label_encoder.transform(y_test)
            n_classes = len(self.label_encoder.classes_)
        else:
            y_train_enc = y_train.values if hasattr(y_train, 'values') else y_train
            y_test_enc = y_test.values if hasattr(y_test, 'values') else y_test
            n_classes = 3

        print("\nTraining models with proper pipeline (Scaler -> SMOTE)...")
        
        models = {}
        
        print("\nTraining LightGBM...")
        try:
            lgb_pipeline = ImbPipeline([
                ('scaler', StandardScaler()),
                ('smote_tomek', SMOTETomek(random_state=random_state)),
                ('lgb', lgb.LGBMClassifier(
                    objective='multiclass', num_class=n_classes,
                    n_estimators=300, learning_rate=0.05, max_depth=6,
                    random_state=random_state, verbose=-1))
            ])
            lgb_pipeline.fit(X_train, y_train_enc)
            models['lgb'] = lgb_pipeline
            print("LightGBM completed")
        except Exception as e:
            print(f"LightGBM failed: {e}")
    
        print("\nTraining Random Forest...")
        try:
            rf_pipeline = ImbPipeline([
                ('scaler', StandardScaler()),
                ('smote_tomek', SMOTETomek(random_state=random_state)),
                ('rf', RandomForestClassifier(
                    n_estimators=300, max_depth=8, random_state=random_state, n_jobs=-1))
            ])
            rf_pipeline.fit(X_train, y_train_enc)
            models['rf'] = rf_pipeline
            print("Random Forest completed")
        except Exception as e:
            print(f"Random Forest failed: {e}")
    
        print("\nTraining CatBoost...")
        try:
            cb_pipeline = ImbPipeline([
                ('scaler', StandardScaler()),
                ('smote_tomek', SMOTETomek(random_state=random_state)),
                ('cb', cb.CatBoostClassifier(
                    iterations=300, depth=6, learning_rate=0.05,
                    loss_function='MultiClass', random_seed=random_state, verbose=False))
            ])
            cb_pipeline.fit(X_train, y_train_enc)
            models['cb'] = cb_pipeline
            print("CatBoost completed")
        except Exception as e:
            print(f"CatBoost failed: {e}")

        print("\nCreating Voting Ensemble...")
        if len(models) > 1:
            estimators = []
            for name, pipeline in models.items():
                classifier = pipeline.named_steps[list(pipeline.named_steps.keys())[-1]]
                estimators.append((name, classifier))
            
            voting_clf = VotingClassifier(estimators=estimators, voting='soft')
            
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            smote_tomek = SMOTETomek(random_state=random_state)
            X_train_resampled, y_train_resampled = smote_tomek.fit_resample(X_train_scaled, y_train_enc)
            voting_clf.fit(X_train_resampled, y_train_resampled)
            
            self.pipeline = ImbPipeline([
                ('scaler', scaler),
                ('smote_tomek', smote_tomek),
                ('voting', voting_clf)
            ])
            print("Voting ensemble completed")
        else:
            print("Only one model available")
            self.pipeline = list(models.values())[0]
    
        print("\nCalibrating model...")
        try:
            if hasattr(self.pipeline, 'named_steps'):
                base_clf = self.pipeline.named_steps[list(self.pipeline.named_steps.keys())[-1]]
            else:
                base_clf = self.pipeline
            
            X_train_cal, X_val_cal, y_train_cal, y_val_cal = train_test_split(
                X_train, y_train_enc, test_size=0.2, random_state=random_state, stratify=y_train_enc)
            
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train_cal)
            smote_tomek = SMOTETomek(random_state=random_state)
            X_train_resampled, y_train_resampled = smote_tomek.fit_resample(X_train_scaled, y_train_cal)
            
            calibrated_clf = CalibratedClassifierCV(base_clf, method='sigmoid', cv=3)
            calibrated_clf.fit(X_train_resampled, y_train_resampled)
            
            self.pipeline = ImbPipeline([
                ('scaler', scaler),
                ('smote_tomek', smote_tomek),
                ('calibrated', calibrated_clf)
            ])
            print("Calibration completed")
        except Exception as e:
            print(f"Calibration failed: {e}")

        try:
            X_test_scaled = self.pipeline.named_steps['scaler'].transform(X_test)
            y_pred = self.pipeline.named_steps['calibrated'].predict(X_test_scaled)
            
            if not self.use_ordinal:
                y_pred_labels = self.label_encoder.inverse_transform(y_pred)
                y_test_labels = y_test
            else:
                inv_map = {v: k for k, v in self.ordinal_map.items()}
                y_pred_labels = [inv_map[p] for p in y_pred]
                y_test_labels = [inv_map[t] for t in y_test_enc]
    
            f1 = f1_score(y_test_labels, y_pred_labels, average='weighted')
            bal_acc = balanced_accuracy_score(y_test_labels, y_pred_labels)
            print(f"\n{'='*50}")
            print(f"Weighted F1 Score: {f1:.2%}")
            print(f"Balanced Accuracy: {bal_acc:.2%}")
            
            print("\nClassification Report:")
            print(classification_report(y_test_labels, y_pred_labels))
            print(f"{'='*50}")
            
        except Exception as e:
            print(f"Evaluation failed: {e}")
            import traceback
            traceback.print_exc()
            f1 = 0.0
            bal_acc = 0.0

        if 'rf' in models:
            rf_pipeline = models['rf']
            rf_model = rf_pipeline.named_steps['rf']
            self.feature_importance = pd.Series(
                rf_model.feature_importances_, index=self.feature_names).sort_values(ascending=False)
            
            print("\nTop 10 Most Important Features:")
            for i, (feat, imp) in enumerate(self.feature_importance.head(10).items(), 1):
                print(f"  {i}. {feat}: {imp:.2%}")

        self.training_date = datetime.now()
        self.model_metadata = {
            'version': '14.0',
            'f1_weighted': float(f1),
            'balanced_accuracy': float(bal_acc),
            'n_features': len(self.feature_names),
            'classes': self.class_names,
            'use_ordinal': self.use_ordinal,
            'mode': self.mode,
            'min_questions': self.min_questions,
            'entropy_threshold': self.entropy_threshold
        }

        print("\n" + "=" * 80)
        print("TRAINING COMPLETED SUCCESSFULLY")
        print("=" * 80)
        return self
    
    def calculate_normalized_entropy(self, proba: np.ndarray) -> float:
        entropy = -np.sum(proba * np.log2(proba + 1e-10))
        max_entropy = np.log2(len(proba))
        return entropy / max_entropy if max_entropy > 0 else 0
    
    def deterministic_imputation(self, question: str) -> float:
        if hasattr(self, 'feature_medians') and question in self.feature_medians:
            return float(self.feature_medians[question])
        
        dist = self.get_real_distribution(question)
        if dist:
            return float(max(dist.items(), key=lambda x: x[1])[0])
        return 2.0
    
    def predict_proba(self, user_data: Dict) -> np.ndarray:
        try:
            cache_key = self._get_cache_key(user_data)
            if cache_key in self._prediction_cache:
                return self._prediction_cache[cache_key]
            
            if len(self._prediction_cache) > self._max_cache_size:
                keys_to_remove = list(self._prediction_cache.keys())[:self._max_cache_size // 5]
                for key in keys_to_remove:
                    del self._prediction_cache[key]
            
            X_df = pd.DataFrame([user_data])
            X_df = self.engineer_features(X_df)
            
            for col in self.feature_names:
                if col not in X_df.columns:
                    if col in self.indirect_questions:
                        X_df[col] = self.deterministic_imputation(col)
                    elif hasattr(self, 'feature_means') and col in self.feature_means:
                        X_df[col] = self.feature_means[col]
                    else:
                        X_df[col] = 0
                else:
                    X_df[col] = X_df[col].fillna(self.feature_medians.get(col, 0))

            X = X_df[self.feature_names]
            
            if hasattr(self.pipeline, 'named_steps'):
                X_scaled = self.pipeline.named_steps['scaler'].transform(X)
                proba = self.pipeline.named_steps['calibrated'].predict_proba(X_scaled)[0]
            else:
                proba = self.pipeline.predict_proba(X)[0]
            
            self._prediction_cache[cache_key] = proba
            return proba
    
        except Exception as e:
            print(f"Prediction error: {e}")
            return np.ones(len(self.class_names)) / len(self.class_names)
    
    def get_prediction(self, user_data: Dict) -> Dict:
        try:
            proba = self.predict_proba(user_data)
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
            
            normalized_entropy = self.calculate_normalized_entropy(proba)
            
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
            
            return {
                'diagnosis': prediction,
                'confidence': confidence,
                'margin': margin,
                'entropy': normalized_entropy,
                'probabilities': all_probs,
                'uncertain': margin < 0.15
            }
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return {
                'diagnosis': "Uncertain",
                'confidence': 0.5,
                'margin': 0.0,
                'entropy': 1.0,
                'probabilities': [(c, 1.0/len(self.class_names)) for c in self.class_names],
                'uncertain': True
            }
    
    def get_real_distribution(self, question: str) -> Dict[int, float]:
        try:
            if question in self.value_distributions:
                return self.value_distributions[question]

            if not hasattr(self, 'X_train_original') or self.X_train_original is None:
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
    
    def calculate_information_gain(self, question: str, user_data: Dict) -> float:
        try:
            cache_key = f"ig_{question}_{self._get_cache_key(user_data)}"
            if cache_key in self._ig_cache:
                return self._ig_cache[cache_key]
            
            current_proba = self.predict_proba(user_data)
            current_entropy = self.calculate_normalized_entropy(current_proba)
            
            if current_entropy < self.entropy_threshold * 0.5:
                return 0.0
            
            dist = self.get_real_distribution(question)
            sorted_answers = sorted(dist.items(), key=lambda x: x[1], reverse=True)
            top_answers = sorted_answers[:3]
            
            expected_entropy = 0.0
            base_data = user_data.copy()
            
            for value, prob in top_answers:
                temp_data = base_data.copy()
                temp_data[question] = value
                new_proba = self.predict_proba(temp_data)
                new_entropy = self.calculate_normalized_entropy(new_proba)
                expected_entropy += prob * new_entropy
            
            ig = current_entropy - expected_entropy
            ig = float(max(0.0, ig))
            
            self._ig_cache[cache_key] = ig
            return ig
            
        except Exception as e:
            print(f"Information gain error: {e}")
            return 0.0
    
    def get_next_question(self, user_data: Dict, asked_questions: set) -> Optional[str]:
        try:
            for q in self.safety_questions:
                if q not in asked_questions and len(asked_questions) >= 3:
                    return q
            
            covered_domains = set()
            for q in asked_questions:
                domain = self.get_question_domain(q)
                covered_domains.add(domain)
            
            candidates = []
            for q in self.assessment_questions:
                if q in asked_questions:
                    continue
                
                ig = self.calculate_information_gain(q, user_data)
                q_domain = self.get_question_domain(q)
                domain_boost = 0.3 if q_domain not in covered_domains else 0.0
                score = ig + domain_boost
                candidates.append((q, score))
            
            if not candidates:
                return None
            
            candidates.sort(key=lambda x: x[1], reverse=True)
            top_k = min(3, len(candidates))
            top_candidates = candidates[:top_k]
            
            weights = []
            for _, score in top_candidates:
                weight = max(0.1, score + 0.1)
                weights.append(weight)
            
            total = sum(weights)
            if total > 0:
                probs = [w / total for w in weights]
            else:
                probs = [1.0 / len(top_candidates)] * len(top_candidates)
            
            selected_idx = random.choices(range(len(top_candidates)), weights=probs, k=1)[0]
            return top_candidates[selected_idx][0]
    
        except Exception as e:
            print(f"Next question error: {e}")
            return None
    
    def update_state(self, user_data: Dict, question: str, answer: int) -> Dict:
        updated_data = user_data.copy()
        updated_data[question] = answer
        return updated_data
    
    def should_stop(self, user_data: Dict, questions_history: List, entropy_history: deque) -> Tuple[bool, Dict]:
        try:
            MAX_QUESTIONS = 8
            
            if len(questions_history) < self.min_questions:
                return False, None
            
            if len(questions_history) >= MAX_QUESTIONS:
                result = self.get_prediction(user_data)
                return True, result
            
            proba = self.predict_proba(user_data)
            current_entropy = self.calculate_normalized_entropy(proba)
            
            entropy_history.append(current_entropy)
            
            if len(entropy_history) >= 3:
                recent_entropies = list(entropy_history)[-3:]
                entropy_changes = [abs(recent_entropies[i] - recent_entropies[i-1]) 
                                  for i in range(1, len(recent_entropies))]
                avg_change = np.mean(entropy_changes) if entropy_changes else 1.0
                
                if current_entropy < self.entropy_threshold and avg_change < 0.05:
                    result = self.get_prediction(user_data)
                    return True, result
            
            confidence = np.max(proba)
            
            if current_entropy < self.entropy_threshold and confidence >= 0.85:
                result = self.get_prediction(user_data)
                return True, result
            
            return False, None
            
        except Exception as e:
            print(f"Stop condition error: {e}")
            return False, None
    
    def run_step(self, user_data: Dict, asked_questions: set, questions_history: List, entropy_history: deque) -> Dict:
        should_stop, result = self.should_stop(user_data, questions_history, entropy_history)
        
        if should_stop:
            return {
                'status': 'complete',
                'result': result
            }
        
        next_q = self.get_next_question(user_data, asked_questions)
        
        if next_q is None:
            result = self.get_prediction(user_data)
            return {
                'status': 'complete',
                'result': result
            }
        
        return {
            'status': 'continue',
            'next_question': next_q,
            'question_text': self.questions_mapping.get(next_q, next_q),
            'answer_options': self.answer_options
        }
    
    def get_local_crisis_resources(self) -> Dict[str, str]:
        return {
            "Egyptian General Secretariat of Mental Health": "08008880700",
            "Hotline from mobile": "0220816831",
            "Emergency": "123"
        }
    
    def check_safety(self, answers: Dict) -> Tuple[int, List[str]]:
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
    
            return risk, factors
        except Exception as e:
            print(f"Safety check error: {e}")
            return 0, []
    
    def save_model(self, path: str = 'models/') -> Optional[str]:
        try:
            if not os.path.exists(path):
                os.makedirs(path)
            
            suffix = "ordinal" if self.use_ordinal else "multiclass"
            model_path = f"{path}/depression_v14_{suffix}_{self.mode}.joblib"
            
            if os.path.exists(model_path):
                os.remove(model_path)
                print(f"Removed old model: {model_path}")
            
            feature_importance_dict = {}
            if hasattr(self, 'feature_importance') and self.feature_importance is not None:
                feature_importance_dict = self.feature_importance.to_dict()
            
            save_data = {
                'version': '14.0',
                'pipeline': self.pipeline,
                'label_encoder': self.label_encoder,
                'feature_names': self.feature_names,
                'class_names': self.class_names,
                'feature_importance': feature_importance_dict,
                'model_metadata': self.model_metadata,
                'questions_mapping': self.questions_mapping,
                'indirect_questions': self.indirect_questions,
                'safety_questions': self.safety_questions,
                'recommendations': self.recommendations,
                'value_distributions': self.value_distributions,
                'use_ordinal': self.use_ordinal,
                'ordinal_map': getattr(self, 'ordinal_map', None),
                'feature_means': getattr(self, 'feature_means', {}),
                'feature_medians': getattr(self, 'feature_medians', {}),
                'feature_modes': getattr(self, 'feature_modes', {}),
                'mode': self.mode,
                'min_questions': self.min_questions,
                'required_domains': self.required_domains,
                'entropy_threshold': self.entropy_threshold,
                'answer_options': self.answer_options,
                'answer_values': self.answer_values
            }
            
            joblib.dump(save_data, model_path)
            print(f"Model saved: {model_path}")
            return model_path
            
        except Exception as e:
            print(f"Error saving model: {e}")
            return None
    
    def load_model(self, path: str):
        print(f"Loading model: {path}")
        data = joblib.load(path)
        
        self.pipeline = data['pipeline']
        self.label_encoder = data['label_encoder']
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
        self.feature_medians = data.get('feature_medians', {})
        self.feature_modes = data.get('feature_modes', {})
        self.mode = data.get('mode', 'clinical')
        self.min_questions = data.get('min_questions', 5)
        self.required_domains = data.get('required_domains', 2)
        self.entropy_threshold = data.get('entropy_threshold', 0.35)
        self.answer_options = data.get('answer_options', {0: "Never", 1: "Rarely", 2: "Sometimes", 3: "Often", 4: "Always"})
        self.answer_values = data.get('answer_values', {"Never": 0, "Rarely": 1, "Sometimes": 2, "Often": 3, "Always": 4})
        
        self.assessment_questions = self.indirect_questions.copy()
        random.shuffle(self.assessment_questions)
        self._prediction_cache = {}
        self._ig_cache = {}
        
        print("Model loaded successfully")
        return self


class ExtendedDepressionScreener(ClinicalDepressionScreenerV14):
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self.anxiety_cols = [
            'Anxious_On_Edge',
            'Unable_Stop_Worrying',
            'Trouble_Relaxing',
            'Easily_Annoyed',
            'Worry_Too_Much',
            'Restless_Cannot_Sit',
            'Afraid_Something_Awful'
        ]
        
        self.stress_cols = [
            'Upset_Academic_Issues',
            'Unable_Control_Academic',
            'Cannot_Cope_Academic_Tasks',
            'Academic_Difficulties_Piling',
            'Angered_Bad_Performance'
        ]
        
        self.anxiety_weights = {
            'Afraid_Something_Awful': 1.5,
            'Unable_Stop_Worrying': 1.3,
            'Anxious_On_Edge': 1.2,
            'Restless_Cannot_Sit': 1.1,
            'Trouble_Relaxing': 1.0,
            'Worry_Too_Much': 1.0,
            'Easily_Annoyed': 0.9
        }
        
        self.stress_weights = {
            'Cannot_Cope_Academic_Tasks': 1.4,
            'Upset_Academic_Issues': 1.3,
            'Academic_Difficulties_Piling': 1.2,
            'Unable_Control_Academic': 1.1,
            'Angered_Bad_Performance': 0.9
        }
    
    def get_extended_scores(self, user_data: Dict) -> Dict:
        prediction_result = self.get_prediction(user_data)
        proba = self.predict_proba(user_data)
        
        if self.use_ordinal:
            inv_ordinal = {v: k for k, v in self.ordinal_map.items()}
            class_weights = {'Not Depressed': 0, 'Mild': 50, 'Severe': 100}
            weighted_score = 0
            for i, p in enumerate(proba):
                label = inv_ordinal.get(i, 'Not Depressed')
                weighted_score += p * class_weights.get(label, 0)
            model_depression_score = weighted_score
        else:
            max_proba = float(np.max(proba))
            model_depression_score = max_proba * 100
        
        anxiety_values = []
        for col in self.anxiety_cols:
            value = user_data.get(col)
            if value is not None:
                anxiety_values.append(value)
        
        if anxiety_values:
            if len(anxiety_values) >= 3:
                weighted_sum = 0
                total_weight = 0
                for col in self.anxiety_cols:
                    value = user_data.get(col)
                    if value is not None:
                        weight = self.anxiety_weights.get(col, 1.0)
                        weighted_sum += value * weight
                        total_weight += weight
                anxiety_raw = weighted_sum / total_weight if total_weight > 0 else np.mean(anxiety_values)
            else:
                anxiety_raw = np.mean(anxiety_values)
            anxiety_score = (anxiety_raw / 4) * 100
        else:
            anxiety_score = 50
        
        stress_values = []
        for col in self.stress_cols:
            value = user_data.get(col)
            if value is not None:
                stress_values.append(value)
        
        if stress_values:
            if len(stress_values) >= 3:
                weighted_sum = 0
                total_weight = 0
                for col in self.stress_cols:
                    value = user_data.get(col)
                    if value is not None:
                        weight = self.stress_weights.get(col, 1.0)
                        weighted_sum += value * weight
                        total_weight += weight
                stress_raw = weighted_sum / total_weight if total_weight > 0 else np.mean(stress_values)
            else:
                stress_raw = np.mean(stress_values)
            stress_score = (stress_raw / 4) * 100
        else:
            stress_score = 50
        
        # Depression score = average of anxiety and stress (logical from symptoms)
        depression_score = (anxiety_score + stress_score) / 2
        
        anxiety_stress_gap = anxiety_score - stress_score
        overall_risk = (depression_score * 0.4) + (anxiety_score * 0.35) + (stress_score * 0.25)
        
        if overall_risk >= 70:
            severity_level = "Severe"
        elif overall_risk >= 40:
            severity_level = "Mild"
        else:
            severity_level = "Minimal"
        
        interpretation = self._get_score_interpretation(depression_score, anxiety_score, stress_score)
        
        return {
            'depression_score': round(depression_score, 1),
            'anxiety_score': round(anxiety_score, 1),
            'stress_score': round(stress_score, 1),
            'anxiety_stress_gap': round(anxiety_stress_gap, 1),
            'overall_risk_score': round(overall_risk, 1),
            'severity_level': severity_level,
            'diagnosis': prediction_result['diagnosis'],
            'confidence': prediction_result['confidence'],
            'uncertain': prediction_result.get('uncertain', False),
            'interpretation': interpretation,
            'class_probabilities': prediction_result.get('probabilities', [])
        }
    
    def _get_score_interpretation(self, depression: float, anxiety: float, stress: float) -> Dict:
        scores = {'depression': depression, 'anxiety': anxiety, 'stress': stress}
        primary_concern = max(scores, key=scores.get)
        
        if depression >= 70:
            summary = "Severe depressive symptoms detected. Immediate professional consultation strongly recommended."
        elif depression >= 40:
            summary = "Moderate depressive symptoms present. Consider speaking with a mental health professional."
        elif anxiety >= 70:
            summary = "High anxiety levels detected. Professional support may be beneficial."
        elif stress >= 70:
            summary = "High stress levels detected. Stress management techniques are recommended."
        elif depression >= 20 or anxiety >= 20 or stress >= 20:
            summary = "Mild symptoms detected. Self-care and monitoring suggested."
        else:
            summary = "No significant symptoms detected. Maintain healthy habits."
        
        recommendations = []
        if anxiety > depression and anxiety > 30:
            recommendations.append("Consider anxiety management techniques: deep breathing, meditation, or grounding exercises.")
        if stress > depression and stress > 30:
            recommendations.append("Academic stress detected. Consider time management and study-life balance strategies.")
        if depression > 50:
            recommendations.append("Professional mental health support is recommended.")
        if anxiety - stress > 20:
            recommendations.append("Anxiety is significantly higher than stress - may indicate generalized anxiety tendency.")
        
        return {
            'summary': summary,
            'primary_concern': primary_concern,
            'recommendations': recommendations,
            'level': 'high' if max(depression, anxiety, stress) >= 70 else 'medium' if max(depression, anxiety, stress) >= 40 else 'low'
        }
    
    def get_detailed_report(self, user_data: Dict) -> str:
        scores = self.get_extended_scores(user_data)
        
        report = f"""
MENTAL HEALTH ASSESSMENT REPORT
================================

PRIMARY SCORES (0-100 scale, higher = more severe)
--------------------------------------------------
Depression Score: {scores['depression_score']:.1f} / 100
Anxiety Score: {scores['anxiety_score']:.1f} / 100
Stress Score: {scores['stress_score']:.1f} / 100

DERIVED METRICS
---------------
Anxiety-Stress Gap: {scores['anxiety_stress_gap']:.1f} points
Overall Risk: {scores['overall_risk_score']:.1f} / 100
Severity Level: {scores['severity_level']}

MODEL PREDICTION
----------------
Diagnosis: {scores['diagnosis']}
Confidence: {scores['confidence']:.1%}
Uncertain: {'Yes' if scores['uncertain'] else 'No'}

INTERPRETATION
--------------
{scores['interpretation']['summary']}

Primary concern: {scores['interpretation']['primary_concern'].upper()}

Recommendations:
"""
        for i, rec in enumerate(scores['interpretation']['recommendations'], 1):
            report += f"{i}. {rec}\n"
        
        report += """
WARNING: This is NOT a clinical diagnosis. For medical advice, please consult a qualified mental health professional.
"""
        return report


def train_and_save_model(data_path='assets/Data/Merged_Surveyyy.csv', mode='clinical'):
    print("=" * 80)
    print("CLINICAL DEPRESSION SCREENER V14.0 - TRAINING MODE")
    print("=" * 80)
    
    try:
        df = pd.read_csv(data_path)
        print(f"Data loaded: {len(df)} samples")
    except Exception as e:
        print(f"Error loading data: {e}")
        return None
    
    try:
        screener = ClinicalDepressionScreenerV14(
            df, 
            use_ordinal=True, 
            enable_shap=False, 
            mode=mode
        )
        screener.train()
        model_path = screener.save_model()
        
        if model_path:
            print(f"\nModel saved successfully: {model_path}")
        else:
            print("\nFailed to save model")
        
        return screener
        
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Train Clinical Depression Screener V14.0')
    parser.add_argument('--data', type=str, default='Merged_Surveyyy.csv', 
                        help='Path to CSV data file')
    parser.add_argument('--mode', type=str, default='clinical', choices=['fast', 'clinical'],
                        help='Mode: fast (screening) or clinical (diagnostic)')
    args = parser.parse_args()
    
    train_and_save_model(data_path=args.data, mode=args.mode)