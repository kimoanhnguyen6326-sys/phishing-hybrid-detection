"""
xgboost_branch.py
-----------------
Nhánh Machine Learning: XGBoost xử lý 15 đặc trưng tĩnh.
"""

import numpy as np
import joblib
from xgboost import XGBClassifier


class XGBoostBranch:
    """
    XGBoost classifier xử lý đặc trưng tĩnh URL.
    """

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int = 5,
        learning_rate: float = 0.05,
        subsample: float = 0.75,
        colsample_bytree: float = 0.75,
        random_state: int = 42
    ):
        self.model = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            
            # === REGULARIZATION - CHỐNG OVERFIT ===
            reg_alpha=1.0,          # L1 regularization
            reg_lambda=1.5,         # L2 regularization
            gamma=0.5,              # Minimum loss reduction để split
            min_child_weight=3,     # Minimum sum of instance weight
            
            random_state=random_state,
            eval_metric='logloss',
            n_jobs=-1
        )
        self.is_trained = False

    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray = None, y_val: np.ndarray = None):
        """
        Huấn luyện XGBoost với early stopping.
        """
        if X_val is not None and y_val is not None:
            self.model.set_params(early_stopping_rounds=30)  # Tăng early stopping
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
        else:
            self.model.fit(X_train, y_train, verbose=False)

        self.is_trained = True
        best_iter = getattr(self.model, 'best_iteration', 'N/A')
        print(f"[XGBoost] Train xong. Best iteration: {best_iter}")

    def get_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise RuntimeError("Gọi train() trước khi get_proba().")
        proba = self.model.predict_proba(X)[:, 1]
        return proba.reshape(-1, 1)

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
        y_pred = self.model.predict(X_test)
        return {
            'accuracy' : accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall'   : recall_score(y_test, y_pred, zero_division=0),
            'f1'       : f1_score(y_test, y_pred, zero_division=0),
        }

    def save(self, path: str):
        joblib.dump(self.model, path)
        print(f"[XGBoost] Đã lưu: {path}")

    def load(self, path: str):
        self.model = joblib.load(path)
        self.is_trained = True
        print(f"[XGBoost] Đã load: {path}")

    def feature_importance(self, feature_names: list = None) -> dict:
        imp = self.model.feature_importances_
        if feature_names:
            return dict(sorted(zip(feature_names, imp), key=lambda x: x[1], reverse=True))
        return dict(enumerate(imp))