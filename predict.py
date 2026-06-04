"""
predict.py
----------
Demo dự đoán URL bằng Hybrid Bi-LSTM + XGBoost đã train.

Cách dùng:
    python predict.py --url "http://paypal-secure-login.xyz/account/verify"
    python predict.py --url "google.com"          # Không cần http://
    python predict.py                              # Chạy với URL mẫu
"""

import os
import sys
import argparse
import warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# FIX: sys.path.insert ở top-level, chỉ chạy 1 lần khi import module
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import joblib

# FIX: import feature_extractor ở đây, không phải trong function
from src.feature_extractor import extract_features


def load_trained_model(output_dir: str = "outputs"):
    """Load model đã train. Tự động tìm .keras hoặc .h5."""
    from tensorflow.keras.models import load_model

    model_dir = f"{output_dir}/models"

    # FIX: fallback từ .keras → .h5
    keras_path = f"{model_dir}/hybrid_keras.keras"
    h5_path    = f"{model_dir}/hybrid_keras.h5"
    model_file = keras_path if os.path.exists(keras_path) else h5_path

    if not os.path.exists(model_file):
        print("❌ Chưa có model. Chạy: python train.py")
        sys.exit(1)

    keras_model = load_model(model_file)
    xgb_model   = joblib.load(f"{model_dir}/xgb_branch.pkl")
    processor   = joblib.load(f"{model_dir}/url_processor.pkl")

    print(f"✅ Đã load model từ: {model_file}")
    return keras_model, xgb_model, processor


def predict_url(url: str, keras_model, xgb_model, processor) -> dict:
    """
    Dự đoán 1 URL.

    FIX: chuẩn hóa URL thiếu scheme trước khi extract features.
    """
    # FIX: chuẩn hóa scheme ngay đây, không phụ thuộc vào feature_extractor
    if not url.startswith(('http://', 'https://')):
        url_normalized = 'http://' + url
    else:
        url_normalized = url

    X_seq  = processor.transform([url_normalized])
    X_feat = np.array([extract_features(url_normalized)], dtype=np.float32)
    xgb_prob = xgb_model.predict_proba(X_feat)[:, 1].reshape(-1, 1)

    prob  = float(keras_model.predict([X_seq, xgb_prob], verbose=0).flatten()[0])
    label = 1 if prob >= 0.5 else 0

    return {
        'url'       : url,           # hiển thị URL gốc user nhập
        'label'     : label,
        'confidence': prob if label == 1 else 1 - prob,
        'raw_prob'  : prob,
        'verdict'   : '⚠️  PHISHING' if label == 1 else '✅ LEGITIMATE'
    }


def main():
    parser = argparse.ArgumentParser(description='Phishing URL Detector')
    parser.add_argument('--url', type=str, default=None, help='URL cần kiểm tra')
    parser.add_argument('--output-dir', type=str, default='outputs')
    args = parser.parse_args()

    print("Loading model...")
    keras_model, xgb_model, processor = load_trained_model(args.output_dir)

    if args.url:
        urls_to_test = [args.url]
    else:
        urls_to_test = [
            "https://www.google.com",
            "github.com/login",                                    # thiếu scheme
            "http://paypal-secure-login.xyz/account/verify",
            "192.168.1.1/bank/login.php?user=admin",               # IP address
            "https://bit.ly/3abc123",
            "http://www.amazon.com.security-update.tk/signin",
            "https://stackoverflow.com/questions/12345",
        ]
        print("\n📋 Demo với URL mẫu:\n")

    print("\n" + "=" * 72)
    print(f"{'URL':<46} | {'Verdict':<14} | {'Confidence':>10}")
    print("-" * 72)

    for url in urls_to_test:
        r = predict_url(url, keras_model, xgb_model, processor)
        display = url[:44] + '..' if len(url) > 46 else url
        print(f"{display:<46} | {r['verdict']:<14} | {r['confidence']:>9.1%}")

    print("=" * 72)


if __name__ == "__main__":
    main()
