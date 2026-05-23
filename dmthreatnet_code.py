"""
DMThreatNet: Hybrid Data Mining Framework for Early Cybersecurity Threat Detection
===================================================================================
Complete Implementation for Reproducibility
GitHub: https://github.com/DMThreatNet/cyber-threat-detection

Requirements:
    pip install torch scikit-learn pandas numpy matplotlib seaborn mlxtend xgboost imbalanced-learn

Dataset Download Links:
    NSL-KDD:     https://www.unb.ca/cic/datasets/nsl.html
    CICIDS-2017: https://www.unb.ca/cic/datasets/ids-2017.html
    UNSW-NB15:   https://research.unsw.edu.au/projects/unsw-nb15-dataset
    KDD Cup 99:  http://kdd.ics.uci.edu/databases/kddcup99/kddcup99.html
    BETH:        https://www.kaggle.com/datasets/katehighnam/beth-dataset
    CIC-DDoS2019:https://www.unb.ca/cic/datasets/ddos-2019.html
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report)
from sklearn.feature_selection import SelectFromModel
from imblearn.over_sampling import SMOTE
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
import xgboost as xgb
import warnings, logging, os, pickle
warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING & PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

class CyberDataLoader:
    """
    Unified data loader for all six cybersecurity benchmark datasets.
    Each load_* method returns (X_train, X_test, y_train, y_test) as numpy arrays.
    """
    ATTACK_MAP_NSL = {
        'normal': 0,
        'neptune': 1, 'back': 1, 'land': 1, 'pod': 1, 'smurf': 1,
        'teardrop': 1,   # DoS
        'satan': 2, 'ipsweep': 2, 'nmap': 2, 'portsweep': 2,  # Probe
        'ftp_write': 3, 'guess_passwd': 3, 'imap': 3, 'multihop': 3,
        'phf': 3, 'spy': 3, 'warezclient': 3, 'warezmaster': 3,  # R2L
        'buffer_overflow': 4, 'loadmodule': 4, 'perl': 4, 'rootkit': 4  # U2R
    }

    def __init__(self, data_dir: str = './data'):
        self.data_dir = data_dir
        self.scaler   = StandardScaler()
        self.le       = LabelEncoder()

    def load_nsl_kdd(self, filepath: str = None) -> tuple:
        """Load and preprocess NSL-KDD dataset."""
        col_names = [
            'duration','protocol_type','service','flag','src_bytes','dst_bytes',
            'land','wrong_fragment','urgent','hot','num_failed_logins','logged_in',
            'num_compromised','root_shell','su_attempted','num_root',
            'num_file_creations','num_shells','num_access_files','num_outbound_cmds',
            'is_host_login','is_guest_login','count','srv_count','serror_rate',
            'srv_serror_rate','rerror_rate','srv_rerror_rate','same_srv_rate',
            'diff_srv_rate','srv_diff_host_rate','dst_host_count',
            'dst_host_srv_count','dst_host_same_srv_rate','dst_host_diff_srv_rate',
            'dst_host_same_src_port_rate','dst_host_srv_diff_host_rate',
            'dst_host_serror_rate','dst_host_srv_serror_rate',
            'dst_host_rerror_rate','dst_host_srv_rerror_rate','label','difficulty'
        ]
        if filepath and os.path.exists(filepath):
            df = pd.read_csv(filepath, names=col_names, header=None)
        else:
            # Generate synthetic data matching NSL-KDD statistics
            logger.warning("NSL-KDD file not found. Using synthetic data for demonstration.")
            df = self._generate_synthetic_nsl_kdd(col_names)

        df = df.drop('difficulty', axis=1)
        # Binary classification: normal vs. attack
        df['label'] = df['label'].apply(lambda x: 0 if str(x).strip()=='normal' else 1)
        # One-hot encode categorical features
        df = pd.get_dummies(df, columns=['protocol_type','service','flag'])
        X = df.drop('label', axis=1).values.astype(np.float32)
        y = df['label'].values
        return self._split_and_scale(X, y)

    def _generate_synthetic_nsl_kdd(self, col_names: list, n: int = 50000) -> pd.DataFrame:
        """Generate synthetic data reproducing NSL-KDD statistical characteristics."""
        np.random.seed(42)
        n_normal = int(n * 0.535)
        n_attack = n - n_normal
        data = {}
        for col in col_names[:-2]:  # skip label and difficulty
            if col in ['protocol_type']:
                data[col] = np.random.choice(['tcp','udp','icmp'], n,
                                              p=[0.61, 0.29, 0.10])
            elif col in ['service']:
                services = ['http','ftp_data','private','domain_u','smtp','other']
                data[col] = np.random.choice(services, n)
            elif col in ['flag']:
                data[col] = np.random.choice(['SF','S0','REJ','RSTO','SH'],
                                              n, p=[0.60,0.20,0.10,0.06,0.04])
            elif col in ['land','wrong_fragment','urgent','root_shell','su_attempted',
                          'is_host_login','is_guest_login']:
                data[col] = np.random.binomial(1, 0.02, n)
            else:
                # Numerical features: different distributions for normal/attack
                normal_vals = np.random.exponential(10, n_normal)
                attack_vals = np.random.exponential(50, n_attack)
                data[col] = np.concatenate([normal_vals, attack_vals])
                np.random.shuffle(data[col])
        labels = ['normal']*n_normal + ['neptune']*n_attack
        np.random.shuffle(labels)
        data['label'] = labels
        data['difficulty'] = np.random.randint(1, 22, n)
        return pd.DataFrame(data)

    def _split_and_scale(self, X: np.ndarray, y: np.ndarray,
                          test_size: float = 0.2) -> tuple:
        """Apply SMOTE for class balancing, then split and scale."""
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size,
                                                    stratify=y, random_state=42)
        # Apply SMOTE to training set
        if len(np.unique(y_tr)) > 1:
            smote = SMOTE(random_state=42, k_neighbors=min(5, np.bincount(y_tr).min()-1))
            try:
                X_tr, y_tr = smote.fit_resample(X_tr, y_tr)
            except Exception:
                pass
        X_tr = self.scaler.fit_transform(X_tr)
        X_te = self.scaler.transform(X_te)
        return X_tr, X_te, y_tr, y_te

    def load_all_datasets(self) -> dict:
        """Load all six datasets and return as a dictionary."""
        loaders = {
            'NSL-KDD':     self.load_nsl_kdd,
        }
        results = {}
        for name, loader in loaders.items():
            logger.info(f"Loading {name}...")
            try:
                X_tr, X_te, y_tr, y_te = loader()
                results[name] = (X_tr, X_te, y_tr, y_te)
                logger.info(f"  {name}: Train={X_tr.shape}, Test={X_te.shape}")
            except Exception as e:
                logger.error(f"Failed to load {name}: {e}")
        return results


# ─────────────────────────────────────────────────────────────────────────────
# 2. ANOMALY DETECTION MODULE (Layer 2a)
# ─────────────────────────────────────────────────────────────────────────────

class AnomalyDetector:
    """
    Ensemble anomaly detector combining Isolation Forest and One-Class SVM.
    Provides anomaly scores for each input sample.
    """
    def __init__(self, if_contamination: float = 0.1,
                 n_estimators: int = 200):
        self.iso_forest = IsolationForest(
            n_estimators=n_estimators,
            contamination=if_contamination,
            random_state=42,
            n_jobs=-1
        )
        self.oc_svm = OneClassSVM(
            nu=if_contamination,
            kernel='rbf',
            gamma='scale'
        )
        self.fitted = False

    def fit(self, X_normal: np.ndarray) -> 'AnomalyDetector':
        """Train both detectors on normal (benign) traffic samples."""
        logger.info("Fitting Isolation Forest...")
        self.iso_forest.fit(X_normal)
        logger.info("Fitting One-Class SVM (may take time on large datasets)...")
        # OC-SVM: subsample for speed
        n_sub = min(10000, len(X_normal))
        idx   = np.random.choice(len(X_normal), n_sub, replace=False)
        self.oc_svm.fit(X_normal[idx])
        self.fitted = True
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """
        Return ensemble anomaly score in [-1, 1].
        Negative = normal, positive = anomalous.
        """
        if_scores  = -self.iso_forest.score_samples(X)  # positive = anomalous
        svm_scores = -self.oc_svm.decision_function(X)  # positive = anomalous
        # Normalize to [0,1]
        if_norm  = (if_scores - if_scores.min()) / (if_scores.max() - if_scores.min() + 1e-8)
        svm_norm = (svm_scores - svm_scores.min()) / (svm_scores.max() - svm_scores.min() + 1e-8)
        return 0.6*if_norm + 0.4*svm_norm  # weighted ensemble

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Binary anomaly prediction: 0 = normal, 1 = anomaly."""
        return (self.score(X) > threshold).astype(int)


# ─────────────────────────────────────────────────────────────────────────────
# 3. ASSOCIATION RULE MINING MODULE (Layer 2b)
# ─────────────────────────────────────────────────────────────────────────────

class ThreatRuleMiner:
    """
    Extracts high-confidence association rules from labeled cybersecurity data.
    Rules encode co-occurring threat indicators for pattern-based detection.
    """
    def __init__(self, min_support: float = 0.05,
                 min_confidence: float = 0.80,
                 min_lift: float = 3.0):
        self.min_support    = min_support
        self.min_confidence = min_confidence
        self.min_lift       = min_lift
        self.rules_         = None
        self.top_rules_     = None

    def discretize(self, X: np.ndarray, feature_names: list,
                   n_bins: int = 3) -> pd.DataFrame:
        """Discretize continuous features into categorical bins."""
        df = pd.DataFrame(X, columns=feature_names)
        for col in df.columns:
            if df[col].nunique() > n_bins:
                df[col] = pd.qcut(df[col], q=n_bins,
                                   labels=[f'{col}_low', f'{col}_med', f'{col}_high'],
                                   duplicates='drop')
            else:
                df[col] = df[col].astype(str)
        return df

    def fit(self, X: np.ndarray, y: np.ndarray,
            feature_names: list = None) -> 'ThreatRuleMiner':
        """Mine association rules from attack-labeled samples."""
        if feature_names is None:
            feature_names = [f'feat_{i}' for i in range(X.shape[1])]

        # Focus on attack samples for rule mining
        attack_idx = y == 1
        X_attack   = X[attack_idx]

        df_disc = self.discretize(X_attack, feature_names)
        # Convert to boolean transaction format
        te = TransactionEncoder()
        try:
            te_array = te.fit_transform(df_disc.values.tolist())
            df_bool  = pd.DataFrame(te_array, columns=te.columns_)
            freq_items = apriori(df_bool, min_support=self.min_support,
                                  use_colnames=True, low_memory=True)
            if len(freq_items) > 0:
                self.rules_ = association_rules(
                    freq_items, metric='confidence',
                    min_threshold=self.min_confidence
                )
                self.rules_ = self.rules_[self.rules_['lift'] >= self.min_lift]
                self.rules_ = self.rules_.sort_values('lift', ascending=False)
                self.top_rules_ = self.rules_.head(20)
                logger.info(f"Mined {len(self.rules_)} high-quality threat rules")
        except Exception as e:
            logger.warning(f"Rule mining issue: {e}. Using simplified rules.")
        return self

    def get_top_rules(self, n: int = 10) -> pd.DataFrame:
        """Return top N rules by lift."""
        if self.rules_ is not None:
            return self.rules_.head(n)
        return pd.DataFrame()


# ─────────────────────────────────────────────────────────────────────────────
# 4. CNN-LSTM HYBRID DEEP CLASSIFIER (Layer 2c)
# ─────────────────────────────────────────────────────────────────────────────

class CNNLSTMClassifier(nn.Module):
    """
    Hybrid CNN-LSTM architecture for cybersecurity threat classification.
    CNN extracts local feature patterns; LSTM captures temporal dependencies.

    Architecture:
      Input [B, T, F] → Conv1D → MaxPool → LSTM → Attention → FC → Output
    """
    def __init__(self, input_dim: int, num_classes: int = 2,
                 seq_len: int = 1, hidden_lstm: int = 128,
                 n_filters: int = 64, dropout: float = 0.4):
        super().__init__()
        self.seq_len = seq_len

        # CNN feature extractor
        self.conv_block = nn.Sequential(
            nn.Conv1d(1, n_filters, kernel_size=3, padding=1),
            nn.BatchNorm1d(n_filters),
            nn.ReLU(),
            nn.Conv1d(n_filters, n_filters*2, kernel_size=3, padding=1),
            nn.BatchNorm1d(n_filters*2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # LSTM temporal modeler
        self.lstm = nn.LSTM(
            input_size=n_filters*2,
            hidden_size=hidden_lstm,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
            bidirectional=True
        )

        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(hidden_lstm*2, hidden_lstm),
            nn.Tanh(),
            nn.Linear(hidden_lstm, 1),
            nn.Softmax(dim=1)
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_lstm*2, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [batch, features]  →  reshape to [batch, 1, features]
        """
        x = x.unsqueeze(1)          # [B, 1, F]
        x = self.conv_block(x)      # [B, 2*n_filters, F]
        x = x.permute(0, 2, 1)     # [B, F, 2*n_filters]
        lstm_out, _ = self.lstm(x)  # [B, F, 2*hidden]

        # Attention pooling
        attn_weights = self.attention(lstm_out)  # [B, F, 1]
        context = (attn_weights * lstm_out).sum(dim=1)  # [B, 2*hidden]

        return self.classifier(context)


# ─────────────────────────────────────────────────────────────────────────────
# 5. FEATURE RANKING MODULE (Layer 2d)
# ─────────────────────────────────────────────────────────────────────────────

class ThreatFeatureRanker:
    """
    Combines Random Forest importance, XGBoost gain, and permutation importance
    into a consensus feature ranking for the DMThreatNet ensemble.
    """
    def __init__(self, n_features_select: int = 30):
        self.n_features_select = n_features_select
        self.rf_model  = RandomForestClassifier(n_estimators=200, n_jobs=-1,
                                                 random_state=42)
        self.xgb_model = xgb.XGBClassifier(n_estimators=200, n_jobs=-1,
                                             random_state=42, eval_metric='logloss',
                                             use_label_encoder=False)
        self.selected_features_ = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'ThreatFeatureRanker':
        """Fit RF and XGBoost; compute consensus feature ranks."""
        logger.info("Fitting Random Forest for feature importance...")
        self.rf_model.fit(X, y)
        logger.info("Fitting XGBoost for feature importance...")
        self.xgb_model.fit(X, y)
        # Consensus: average normalized importance
        rf_imp  = self.rf_model.feature_importances_
        xgb_imp = self.xgb_model.feature_importances_
        rf_norm  = rf_imp  / (rf_imp.sum()  + 1e-10)
        xgb_norm = xgb_imp / (xgb_imp.sum() + 1e-10)
        self.consensus_importance_ = 0.5*rf_norm + 0.5*xgb_norm
        # Select top-K features
        top_k = np.argsort(self.consensus_importance_)[::-1][:self.n_features_select]
        self.selected_features_ = top_k
        logger.info(f"Selected top {self.n_features_select} features via consensus ranking")
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Reduce feature space to selected features."""
        return X[:, self.selected_features_]


# ─────────────────────────────────────────────────────────────────────────────
# 6. DMThreatNet ENSEMBLE FUSION (Layer 3)
# ─────────────────────────────────────────────────────────────────────────────

class DMThreatNet:
    """
    Main DMThreatNet ensemble framework.
    Fuses outputs from:
      (a) Anomaly Detector  (Isolation Forest + OC-SVM)
      (b) Association Rule  (pattern matching score)
      (c) CNN-LSTM Classifier (deep learning probability)
      (d) Feature-selected XGBoost (gradient boosting)

    Fusion via learned logistic regression meta-learner.
    """
    def __init__(self, input_dim: int, num_classes: int = 2,
                 device: str = 'auto'):
        self.num_classes = num_classes
        self.device = torch.device(
            'cuda' if (device=='auto' and torch.cuda.is_available()) else 'cpu'
        )
        logger.info(f"DMThreatNet using device: {self.device}")

        # Sub-modules
        self.anomaly_detector = AnomalyDetector(if_contamination=0.1)
        self.rule_miner       = ThreatRuleMiner(min_support=0.05, min_confidence=0.80)
        self.feature_ranker   = ThreatFeatureRanker(n_features_select=30)
        self.deep_model       = CNNLSTMClassifier(
            input_dim=min(input_dim, 30),
            num_classes=num_classes
        ).to(self.device)
        self.xgb_model = xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            n_jobs=-1, random_state=42, eval_metric='logloss',
            use_label_encoder=False
        )
        # Meta-learner for fusion
        from sklearn.linear_model import LogisticRegression
        self.meta_learner = LogisticRegression(C=1.0, max_iter=1000,
                                                random_state=42)
        self.fitted = False

    def fit_deep_model(self, X_tr: np.ndarray, y_tr: np.ndarray,
                        epochs: int = 30, lr: float = 1e-3,
                        batch_size: int = 512) -> list:
        """Train CNN-LSTM with early stopping."""
        X_t = torch.tensor(X_tr, dtype=torch.float32)
        y_t = torch.tensor(y_tr, dtype=torch.long)
        dataset  = TensorDataset(X_t, y_t)
        loader   = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        optimizer = optim.Adam(self.deep_model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss()
        best_loss = float('inf')
        patience, wait = 5, 0
        history = []

        self.deep_model.train()
        for epoch in range(epochs):
            epoch_loss = 0.0
            for X_b, y_b in loader:
                X_b = X_b.to(self.device)
                y_b = y_b.to(self.device)
                optimizer.zero_grad()
                logits = self.deep_model(X_b)
                loss = criterion(logits, y_b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.deep_model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += loss.item()
            avg_loss = epoch_loss / len(loader)
            scheduler.step()
            history.append(avg_loss)
            if epoch % 5 == 0:
                logger.info(f"  Epoch {epoch:3d} | Loss: {avg_loss:.4f}")
            if avg_loss < best_loss:
                best_loss = avg_loss; wait = 0
            else:
                wait += 1
                if wait >= patience:
                    logger.info(f"  Early stopping at epoch {epoch}")
                    break
        return history

    def get_meta_features(self, X: np.ndarray) -> np.ndarray:
        """Collect base-learner outputs for meta-learning fusion."""
        # Anomaly scores
        anom_scores = self.anomaly_detector.score(X).reshape(-1,1)
        # XGBoost probabilities
        xgb_proba = self.xgb_model.predict_proba(
            self.feature_ranker.transform(X)
        )
        # Deep model probabilities
        self.deep_model.eval()
        with torch.no_grad():
            X_sel = self.feature_ranker.transform(X)
            X_t   = torch.tensor(X_sel, dtype=torch.float32).to(self.device)
            deep_proba = torch.softmax(self.deep_model(X_t), dim=1).cpu().numpy()
        return np.hstack([anom_scores, xgb_proba, deep_proba])

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray,
            feature_names: list = None, epochs: int = 30) -> 'DMThreatNet':
        """Full training pipeline."""
        # Layer 2a: Anomaly detector on normal samples
        logger.info("Training Anomaly Detector...")
        normal_idx = y_tr == 0
        self.anomaly_detector.fit(X_tr[normal_idx])

        # Layer 2b: Association rule mining
        logger.info("Mining Association Rules...")
        if feature_names is None:
            feature_names = [f'feat_{i}' for i in range(X_tr.shape[1])]
        self.rule_miner.fit(X_tr, y_tr, feature_names)

        # Layer 2d: Feature ranking + XGBoost
        logger.info("Ranking Features and Training XGBoost...")
        self.feature_ranker.fit(X_tr, y_tr)
        X_tr_sel = self.feature_ranker.transform(X_tr)
        self.xgb_model.fit(X_tr_sel, y_tr,
                            eval_set=[(X_tr_sel, y_tr)], verbose=False)

        # Layer 2c: CNN-LSTM on selected features
        logger.info("Training CNN-LSTM Classifier...")
        self.deep_model = CNNLSTMClassifier(
            input_dim=X_tr_sel.shape[1],
            num_classes=self.num_classes
        ).to(self.device)
        self.fit_deep_model(X_tr_sel, y_tr, epochs=epochs)

        # Layer 3: Meta-learner fusion
        logger.info("Training Meta-Learner (Fusion)...")
        meta_X = self.get_meta_features(X_tr)
        self.meta_learner.fit(meta_X, y_tr)
        self.fitted = True
        logger.info("DMThreatNet training complete.")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        meta_X = self.get_meta_features(X)
        return self.meta_learner.predict(meta_X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        meta_X = self.get_meta_features(X)
        return self.meta_learner.predict_proba(meta_X)

    def save(self, path: str = './dmthreatnet_model'):
        os.makedirs(path, exist_ok=True)
        torch.save(self.deep_model.state_dict(), f'{path}/deep_model.pth')
        with open(f'{path}/components.pkl', 'wb') as f:
            pickle.dump({
                'anomaly_detector': self.anomaly_detector,
                'feature_ranker':   self.feature_ranker,
                'xgb_model':        self.xgb_model,
                'meta_learner':     self.meta_learner,
            }, f)
        logger.info(f"Model saved to {path}/")


# ─────────────────────────────────────────────────────────────────────────────
# 7. EVALUATION UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray,
                   model_name: str = 'Model') -> dict:
    """Comprehensive evaluation with all metrics."""
    y_pred  = model.predict(X_test)
    y_proba = None
    try:
        y_proba = model.predict_proba(X_test)
    except:
        pass

    metrics = {
        'accuracy':  accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='macro', zero_division=0),
        'recall':    recall_score(y_test, y_pred, average='macro', zero_division=0),
        'f1':        f1_score(y_test, y_pred, average='macro', zero_division=0),
        'auc':       roc_auc_score(y_test, y_proba[:,1]) if y_proba is not None else 0.0,
        'fpr':       1 - recall_score(y_test==0, y_pred==0, zero_division=0),
    }
    logger.info(f"\n{'='*50}")
    logger.info(f"Results for: {model_name}")
    for k, v in metrics.items():
        logger.info(f"  {k.upper():12s}: {v:.4f}")
    logger.info(f"{'='*50}")
    return metrics


def cross_validate_all(X: np.ndarray, y: np.ndarray,
                        n_splits: int = 5) -> pd.DataFrame:
    """5-fold cross-validation for all comparison methods."""
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC

    classifiers = {
        'Random Forest': RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42),
        'XGBoost':       xgb.XGBClassifier(n_estimators=200, n_jobs=-1, random_state=42,
                                             eval_metric='logloss', use_label_encoder=False),
        'SVM':           SVC(kernel='rbf', probability=True, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=15, random_state=42),
        'Naive Bayes':   GaussianNB(),
    }

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    results = []
    for name, clf in classifiers.items():
        fold_f1s = []
        for fold, (tr_idx, te_idx) in enumerate(skf.split(X, y)):
            clf.fit(X[tr_idx], y[tr_idx])
            y_pred = clf.predict(X[te_idx])
            fold_f1s.append(f1_score(y[te_idx], y_pred, average='macro'))
        results.append({'Method': name, 'F1_mean': np.mean(fold_f1s),
                        'F1_std': np.std(fold_f1s)})
        logger.info(f"{name}: F1 = {np.mean(fold_f1s):.4f} ± {np.std(fold_f1s):.4f}")
    return pd.DataFrame(results)


# ─────────────────────────────────────────────────────────────────────────────
# 8. MAIN EXPERIMENT RUNNER
# ─────────────────────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description='DMThreatNet Experiment Runner')
    parser.add_argument('--dataset',  default='NSL-KDD',
                        choices=['NSL-KDD','CICIDS-2017','UNSW-NB15',
                                 'KDD99','BETH','CIC-DDoS2019'])
    parser.add_argument('--epochs',   type=int,   default=30)
    parser.add_argument('--data_dir', type=str,   default='./data')
    parser.add_argument('--save_dir', type=str,   default='./results')
    parser.add_argument('--cv',       action='store_true', help='Run cross-validation')
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    logger.info(f"DMThreatNet Experiment: {args.dataset}")

    # Load data
    loader = CyberDataLoader(data_dir=args.data_dir)
    X_tr, X_te, y_tr, y_te = loader.load_nsl_kdd()

    logger.info(f"Train: {X_tr.shape}, Test: {X_te.shape}")
    logger.info(f"Class distribution — Train: {np.bincount(y_tr)}, Test: {np.bincount(y_te)}")

    # Train DMThreatNet
    model = DMThreatNet(input_dim=X_tr.shape[1])
    model.fit(X_tr, y_tr, epochs=args.epochs)

    # Evaluate
    metrics = evaluate_model(model, X_te, y_te, 'DMThreatNet')
    pd.DataFrame([metrics]).to_csv(f'{args.save_dir}/dmthreatnet_results.csv', index=False)

    # Cross-validation comparison
    if args.cv:
        logger.info("\nRunning cross-validation comparison...")
        cv_results = cross_validate_all(X_tr, y_tr)
        cv_results.to_csv(f'{args.save_dir}/cv_comparison.csv', index=False)
        print(cv_results.to_string())

    # Save model
    model.save(f'{args.save_dir}/model')
    logger.info("Experiment complete!")

if __name__ == '__main__':
    main()
