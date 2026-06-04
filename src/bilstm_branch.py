"""
bilstm_branch.py
----------------
Nhánh Deep Learning: Bi-LSTM xử lý chuỗi URL theo ký tự.

Tham khảo:
    Le et al. (2018). URLNet. arXiv:1802.03162
    Zhang et al. (2015). Char-level CNN. arXiv:1509.01626

Điều chỉnh so với URLNet gốc:
    - Thay 1D-CNN bằng Bi-LSTM để capture context 2 chiều
    - Thêm Dropout để giảm overfitting
    - Thêm LayerNormalization để ổn định training (khớp với README)
"""

from tensorflow.keras import layers


def build_bilstm_branch(
    input_len: int,
    vocab_size: int,
    embed_dim: int = 32,
    lstm_units: int = 64,
    dropout_rate: float = 0.3
) -> tuple:
    """
    Xây dựng nhánh Bi-LSTM.

    Args:
        input_len   : Độ dài chuỗi đầu vào (max_len URLProcessor)
        vocab_size  : Vocab size của tokenizer
        embed_dim   : Chiều embedding mỗi ký tự
        lstm_units  : Số đơn vị LSTM mỗi chiều
                      (Bi-LSTM layer 1 output = lstm_units * 2)
                      (Bi-LSTM layer 2 output = lstm_units // 2 * 2 = lstm_units)
        dropout_rate: Dropout rate

    Returns:
        (input_tensor, output_tensor) — shape output: (batch, 64)
    """
    inputs = layers.Input(shape=(input_len,), name='url_char_input')

    # Embedding: ký tự → vector
    # mask_zero=True bỏ qua padding khi tính LSTM
    x = layers.Embedding(
        input_dim=vocab_size,
        output_dim=embed_dim,
        mask_zero=True,
        name='char_embedding'
    )(inputs)

    # Bi-LSTM Layer 1: return_sequences=True để stack lên layer 2
    x = layers.Bidirectional(
        layers.LSTM(lstm_units, return_sequences=True, name='lstm_1'),
        name='bilstm_1'
    )(x)
    # FIX: Thêm LayerNormalization — README đề cập nhưng code cũ thiếu
    x = layers.LayerNormalization(name='layer_norm_1')(x)
    x = layers.Dropout(dropout_rate, name='dropout_1')(x)

    # Bi-LSTM Layer 2: return_sequences=False → lấy output cuối
    # lstm_units // 2 mỗi chiều → output = lstm_units chiều
    x = layers.Bidirectional(
        layers.LSTM(lstm_units // 2, return_sequences=False, name='lstm_2'),
        name='bilstm_2'
    )(x)
    x = layers.Dropout(dropout_rate, name='dropout_2')(x)

    # Projection: nén về 64-d để concatenate với XGBoost branch
    # Output dimension = 64 (khớp với hybrid_model.py comment "64-d vector")
    output = layers.Dense(64, activation='relu', name='bilstm_proj')(x)

    return inputs, output


def get_bilstm_output_dim() -> int:
    """Output dimension của nhánh Bi-LSTM = 64."""
    return 64
