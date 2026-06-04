"""
feature_extractor.py
--------------------
Trích xuất các đặc trưng tĩnh từ chuỗi URL (không cần gọi API ngoài).

Tham khảo:
    [1] Shahrivari et al. (2020). Phishing Detection Using Machine Learning
        Techniques. arXiv:2009.11116
    [3] Sahoo et al. (2017). Malicious URL Detection using Machine Learning:
        A Survey. arXiv:1701.07179

Lưu ý: Tất cả đặc trưng đều LOCAL (không cần WHOIS/DNS/HTTP request).
"""

import re
import numpy as np
from urllib.parse import urlparse

SHORTENING_SERVICES = {
    'bit.ly', 'tinyurl.com', 'goo.gl', 't.co', 'ow.ly',
    'is.gd', 'buff.ly', 'adf.ly', 'tiny.cc', 'sh.st'
}

SUSPICIOUS_TLDS = {
    '.xyz', '.tk', '.ml', '.ga', '.cf', '.gq', '.pw',
    '.top', '.click', '.link', '.online', '.site', '.work'
}


def _normalize_url(url: str) -> str:
    """
    *** FIX QUAN TRỌNG ***
    71.1% URL trong dataset malicious_phish.csv không có scheme.
    urlparse() sẽ hiểu sai domain/path nếu thiếu scheme.
    Ví dụ: urlparse('paypal.com/login').netloc == '' (rỗng!)
    """
    url = url.strip()
    if not url.startswith(('http://', 'https://')):
        url = 'http://' + url
    return url


def extract_features(url: str) -> list:
    """
    Trích xuất 15 đặc trưng tĩnh từ 1 URL.

    Args:
        url: URL thô (có hoặc không có scheme)

    Returns:
        list[float]: Vector 15 chiều, mỗi giá trị trong [0, 1]
    """
    url = _normalize_url(url)

    try:
        parsed = urlparse(url)
        domain = parsed.netloc.lower()
        path   = parsed.path.lower()
        query  = parsed.query.lower()
        full   = url.lower()
    except Exception:
        return [0.0] * 15

    features = []

    # --- Nhóm 1: Cấu trúc URL ---
    # F1: Độ dài URL (log-scale để tránh outlier, max URL ~2000 ký tự)
    features.append(min(np.log1p(len(url)) / 10.0, 1.0))

    # F2: Số dấu chấm trong domain (nhiều = nhiều subdomain = đáng ngờ)
    features.append(min(domain.count('.') / 5.0, 1.0))

    # F3: Số dấu gạch ngang trong domain (typosquatting: paypa-l.com)
    features.append(min(domain.count('-') / 5.0, 1.0))

    # F4: Số thư mục trong path
    features.append(min(path.count('/') / 10.0, 1.0))

    # F5: Có ký tự @ không (trình duyệt bỏ qua phần trước @)
    features.append(1.0 if '@' in url else 0.0)

    # F6: Dùng địa chỉ IP thay domain (dấu hiệu phishing mạnh)
    ip_pattern = r'(\d{1,3}\.){3}\d{1,3}'
    features.append(1.0 if re.search(ip_pattern, domain) else 0.0)

    # F7: Dùng dịch vụ rút gọn URL
    features.append(1.0 if any(s in domain for s in SHORTENING_SERVICES) else 0.0)

    # F8: Có HTTPS không (1 = an toàn hơn)
    features.append(1.0 if parsed.scheme == 'https' else 0.0)

    # F9: Có "https" giả mạo trong tên domain (http://https-paypal.com)
    features.append(1.0 if 'https' in domain else 0.0)

    # F10: Số ký tự đặc biệt trong URL
    special_chars = sum(1 for c in url if c in '!$&\'()*+,;=%~`^{}[]|\\<>')
    features.append(min(special_chars / 20.0, 1.0))

    # --- Nhóm 2: Hành vi đáng ngờ ---
    # F11: FIX — chỉ kiểm tra trong path+query, KHÔNG check domain
    # (paypal.com hợp lệ sẽ bị đánh dấu sai nếu check toàn bộ URL)
    suspicious_words = ['login', 'signin', 'verify', 'secure', 'account',
                        'update', 'confirm', 'banking', 'paypal', 'ebay']
    path_query = path + '?' + query
    features.append(1.0 if any(w in path_query for w in suspicious_words) else 0.0)

    # F12: Số subdomain
    parts = domain.split('.')
    num_subdomains = max(0, len(parts) - 2)
    features.append(min(num_subdomains / 3.0, 1.0))

    # F13: Độ dài domain
    features.append(min(len(domain) / 50.0, 1.0))

    # F14: TLD đáng ngờ
    tld = '.' + domain.split('.')[-1] if '.' in domain else ''
    features.append(1.0 if tld in SUSPICIOUS_TLDS else 0.0)

    # F15: Tỷ lệ chữ số trong URL
    digit_ratio = sum(c.isdigit() for c in url) / max(len(url), 1)
    features.append(min(digit_ratio * 3.0, 1.0))

    return features


def extract_batch(url_list: list) -> np.ndarray:
    """
    Trích xuất features cho toàn bộ danh sách URL.

    Returns:
        np.ndarray shape (N, 15)
    """
    return np.array([extract_features(url) for url in url_list], dtype=np.float32)


FEATURE_NAMES = [
    'url_length_log',
    'dot_count',
    'hyphen_count',
    'slash_count',
    'has_at_symbol',
    'has_ip_address',
    'is_url_shortener',
    'has_https',
    'fake_https_in_domain',
    'special_char_count',
    'has_suspicious_words',
    'num_subdomains',
    'domain_length',
    'suspicious_tld',
    'digit_ratio',
]
