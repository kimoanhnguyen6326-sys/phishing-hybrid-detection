# train.py

import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import Model, layers

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.url_processor import URLProcessor
from src.feature_extractor import extract_batch, FEATURE_NAMES
from src.bilstm_branch import build_bilstm_branch
from src.xgboost_branch import XGBoostBranch
from src.hybrid_model import build_hybrid_model, get_callbacks
from src.utils import (
    load_iscx_dataset,
    load_custom_dataset,
    evaluate_model,
    print_results_table,
    plot_confusion_matrix,
    plot_training_history,
    plot_feature_importance
)

# ============================================================
# CONFIG
# ============================================================

DATA_PATH = "data/raw/malicious_phish.csv"
DATA_FORMAT = "iscx"

MAX_URL_LEN = 200
EMBED_DIM = 32
LSTM_UNITS = 64
DROPOUT = 0.3

EPOCHS = 20
BATCH_SIZE = 64

TEST_SIZE = 0.20
VAL_SIZE = 0.10

RANDOM_STATE = 42

OUTPUT_DIR = "outputs"

# ============================================================


def build_bilstm_classifier(
    input_len,
    vocab_size,
    embed_dim,
    lstm_units,
    dropout_rate
):
    """
    BiLSTM standalone model
    """

    bilstm_input, bilstm_output = build_bilstm_branch(
        input_len=input_len,
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        lstm_units=lstm_units,
        dropout_rate=dropout_rate
    )

    prediction = layers.Dense(
        1,
        activation="sigmoid",
        name="bilstm_prediction"
    )(bilstm_output)

    model = Model(
        inputs=bilstm_input,
        outputs=prediction,
        name="BiLSTM_Standalone"
    )

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(f"{OUTPUT_DIR}/models", exist_ok=True)

    print("=" * 70)
    print("HYBRID Bi-LSTM + XGBOOST PHISHING DETECTOR")
    print("=" * 70)

    # ========================================================
    # LOAD DATA
    # ========================================================

    print("\n[1/8] Loading dataset...")

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(DATA_PATH)

    if DATA_FORMAT == "iscx":
        df = load_iscx_dataset(DATA_PATH)
    else:
        df = load_custom_dataset(DATA_PATH)

    urls = df["url"].tolist()
    labels = df["label"].values

    print("\nDataset distribution:")
    print(pd.Series(labels).value_counts())
    print(
        pd.Series(labels)
        .value_counts(normalize=True)
        .sort_index() * 100
    )

    # ========================================================
    # SPLIT
    # ========================================================

    print("\n[2/8] Train/Val/Test split...")

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        urls,
        labels,
        test_size=TEST_SIZE,
        stratify=labels,
        random_state=RANDOM_STATE
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval,
        y_trainval,
        test_size=VAL_SIZE / (1 - TEST_SIZE),
        stratify=y_trainval,
        random_state=RANDOM_STATE
    )

    print(f"Train: {len(X_train):,}")
    print(f"Val  : {len(X_val):,}")
    print(f"Test : {len(X_test):,}")

    # ========================================================
    # CLASS WEIGHT
    # ========================================================

    cw = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y_train),
        y=y_train
    )

    class_weight_dict = {
        0: float(cw[0]),
        1: float(cw[1])
    }

    print("\nClass Weights:")
    print(class_weight_dict)

    # ========================================================
    # TOKENIZE
    # ========================================================

    print("\n[3/8] Tokenizing URLs...")

    processor = URLProcessor(max_len=MAX_URL_LEN)

    X_seq_train = processor.fit_transform(X_train)
    X_seq_val = processor.transform(X_val)
    X_seq_test = processor.transform(X_test)

    vocab_size = processor.get_vocab_size()

    print(f"Vocabulary size: {vocab_size}")

    # ========================================================
    # FEATURE EXTRACTION
    # ========================================================

    print("\n[4/8] Extracting handcrafted features...")

    X_feat_train = extract_batch(X_train)
    X_feat_val = extract_batch(X_val)
    X_feat_test = extract_batch(X_test)

    print("Feature matrix:", X_feat_train.shape)

    # ========================================================
    # XGBOOST
    # ========================================================

    print("\n[5/8] Training XGBoost...")

    xgb = XGBoostBranch()

    t0 = time.time()

    xgb.train(
        X_feat_train,
        y_train,
        X_feat_val,
        y_val
    )

    xgb_train_time = time.time() - t0

    xgb_prob_train = xgb.get_proba(X_feat_train)
    xgb_prob_val = xgb.get_proba(X_feat_val)
    xgb_prob_test = xgb.get_proba(X_feat_test)

    # ========================================================
    # BILSTM
    # ========================================================

    print("\n[6/8] Training BiLSTM standalone...")

    bilstm_model = build_bilstm_classifier(
        input_len=MAX_URL_LEN,
        vocab_size=vocab_size,
        embed_dim=EMBED_DIM,
        lstm_units=LSTM_UNITS,
        dropout_rate=DROPOUT
    )

    t0 = time.time()

    bilstm_history = bilstm_model.fit(
        X_seq_train,
        y_train,
        validation_data=(X_seq_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=get_callbacks(5),
        class_weight=class_weight_dict,
        verbose=1
    )

    bilstm_train_time = time.time() - t0

    bilstm_prob = bilstm_model.predict(
        X_seq_test,
        verbose=0
    ).flatten()

    bilstm_pred = (bilstm_prob >= 0.5).astype(int)

    # ========================================================
    # HYBRID
    # ========================================================

    print("\n[7/8] Training Hybrid...")

    bilstm_input, bilstm_output = build_bilstm_branch(
        input_len=MAX_URL_LEN,
        vocab_size=vocab_size,
        embed_dim=EMBED_DIM,
        lstm_units=LSTM_UNITS,
        dropout_rate=DROPOUT
    )

    hybrid_model = build_hybrid_model(
        bilstm_input,
        bilstm_output,
        xgb_feature_dim=1,
        dropout_rate=DROPOUT
    )

    hybrid_model.summary()

    t0 = time.time()

    hybrid_history = hybrid_model.fit(
        [X_seq_train, xgb_prob_train],
        y_train,
        validation_data=(
            [X_seq_val, xgb_prob_val],
            y_val
        ),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=get_callbacks(5),
        class_weight=class_weight_dict,
        verbose=1
    )

    hybrid_train_time = time.time() - t0

    t0 = time.time()

    hybrid_prob = hybrid_model.predict(
        [X_seq_test, xgb_prob_test],
        verbose=0
    ).flatten()

    hybrid_test_time = time.time() - t0

    hybrid_pred = (hybrid_prob >= 0.5).astype(int)

    # ========================================================
    # EVALUATION
    # ========================================================

    print("\n[8/8] Evaluation...")

    xgb_prob_flat = xgb_prob_test.flatten()

    results = [

        evaluate_model(
            "XGBoost",
            y_test,
            (xgb_prob_flat >= 0.5).astype(int),
            y_prob=xgb_prob_flat,
            train_time=xgb_train_time
        ),

        evaluate_model(
            "BiLSTM",
            y_test,
            bilstm_pred,
            y_prob=bilstm_prob,
            train_time=bilstm_train_time
        ),

        evaluate_model(
            "Hybrid",
            y_test,
            hybrid_pred,
            y_prob=hybrid_prob,
            train_time=hybrid_train_time,
            test_time=hybrid_test_time
        )
    ]

    print_results_table(results)

    # ========================================================
    # SAVE
    # ========================================================

    print("\nSaving models...")

    bilstm_model.save(
        f"{OUTPUT_DIR}/models/bilstm.keras"
    )

    hybrid_model.save(
        f"{OUTPUT_DIR}/models/hybrid.keras"
    )

    xgb.save(
        f"{OUTPUT_DIR}/models/xgb.pkl"
    )

    joblib.dump(
        processor,
        f"{OUTPUT_DIR}/models/url_processor.pkl"
    )

    plot_confusion_matrix(
        y_test,
        hybrid_pred,
        save_path=f"{OUTPUT_DIR}/confusion_matrix.png"
    )

    plot_training_history(
        hybrid_history,
        save_path=f"{OUTPUT_DIR}/training_history.png"
    )

    plot_feature_importance(
        xgb.feature_importance(FEATURE_NAMES),
        save_path=f"{OUTPUT_DIR}/feature_importance.png"
    )

    pd.DataFrame(results).to_csv(
        f"{OUTPUT_DIR}/results.csv",
        index=False
    )

    print("\nDone!")
    print(f"Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()