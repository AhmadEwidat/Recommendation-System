import numpy as np
import tensorflow as tf
import joblib
from .custom_layers import TimeDecayAttentionLayer

model = tf.keras.models.load_model("final_recommendation_model.keras", custom_objects={'TimeDecayAttentionLayer': TimeDecayAttentionLayer})
TRAINING_COLS = joblib.load("training_columns.joblib")
CAT_COLS = [c for c in TRAINING_COLS if c.startswith(("gender_","type_","cat_"))]
CAT_LEN = len(CAT_COLS)
NUM_LEN = 8
ENCODERS = joblib.load("encoders.joblib")
MAX_SEQ_LENGTH = 20

def _vocab_limits():
    user_vocab = model.get_layer("user_embedding").input_dim
    prod_vocab = model.get_layer("product_embedding").input_dim
    return user_vocab, prod_vocab

def _validate_lengths(numerical_features, categorical_features):
    if len(numerical_features) != NUM_LEN:
        raise ValueError(f"numerical_features length {len(numerical_features)} != expected {NUM_LEN}")
    if len(categorical_features) != CAT_LEN:
        raise ValueError(f"categorical_features length {len(categorical_features)} != expected {CAT_LEN}")

def _pad_or_truncate(seq, length, pad_value=0):
    s = list(seq)
    if len(s) < length:
        s = s + [pad_value] * (length - len(s))
    else:
        s = s[:length]
    return s

def _np_inputs(user_id, product_id, product_history, time_diff_history, numerical_features, categorical_features):
    ph = _pad_or_truncate(product_history, MAX_SEQ_LENGTH, 0)
    td = _pad_or_truncate(time_diff_history, MAX_SEQ_LENGTH, 0.0)
    return {
        'user_id': np.array([[user_id]]),
        'product_id': np.array([[product_id]]),
        'product_history': np.array([ph]),
        'time_diff_history': np.array([td]),
        'numerical_features': np.array([numerical_features]),
        'categorical_features': np.array([categorical_features]),
    }

def predict_single(user_id, product_id, product_history, time_diff_history, numerical_features, categorical_features):
    _validate_lengths(numerical_features, categorical_features)
    uv, pv = _vocab_limits()
    if not (0 <= user_id < uv):
        raise ValueError(f"user_id index {user_id} is out of range [0,{uv})")
    if not (0 <= product_id < pv):
        raise ValueError(f"product_id index {product_id} is out of range [0,{pv})")
    inputs = _np_inputs(user_id, product_id, product_history, time_diff_history, numerical_features, categorical_features)
    pred_prob = model.predict(inputs)[0][0]
    return float(pred_prob), int(pred_prob > 0.5)

def _encode_or_unknown(le, raw):
    s = str(raw)
    if s in le.classes_:
        return int(le.transform([s])[0])
    return int(le.transform(["unknown"])[0])

def _encode_history_raw(prod_le, history_raw):
    out = []
    for x in history_raw:
        if x == 0:
            out.append(0)
        else:
            out.append(_encode_or_unknown(prod_le, x))
    return out

def predict_single_raw(user_id_raw, product_id_raw, product_history_raw, time_diff_history, numerical_features, categorical_features):
    _validate_lengths(numerical_features, categorical_features)
    user_le = ENCODERS["user_id"]
    prod_le = ENCODERS["product_id"]
    user_id = _encode_or_unknown(user_le, user_id_raw)
    product_id = _encode_or_unknown(prod_le, product_id_raw)
    uv, pv = _vocab_limits()
    if not (0 <= user_id < uv):
        raise ValueError(f"Encoded user_id {user_id} out of range [0,{uv})")
    if not (0 <= product_id < pv):
        raise ValueError(f"Encoded product_id {product_id} out of range [0,{pv})")
    product_history_enc = _encode_history_raw(prod_le, product_history_raw)
    inputs = _np_inputs(user_id, product_id, product_history_enc, time_diff_history, numerical_features, categorical_features)
    pred_prob = model.predict(inputs)[0][0]
    return float(pred_prob), int(pred_prob > 0.5)

def score_candidates(user_id, product_history, time_diff_history, numerical_features, categorical_features, candidate_products, top_k=10):
    _validate_lengths(numerical_features, categorical_features)
    uv, pv = _vocab_limits()
    if not (0 <= user_id < uv):
        raise ValueError(f"user_id index {user_id} is out of range [0,{uv})")
    scores = []
    for pid in candidate_products:
        if 0 <= pid < pv:
            inputs = _np_inputs(user_id, pid, product_history, time_diff_history, numerical_features, categorical_features)
            pred_prob = model.predict(inputs)[0][0]
            scores.append((pid, float(pred_prob)))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]

def score_candidates_raw(user_id_raw, product_history_raw, time_diff_history, numerical_features, categorical_features, candidate_products_raw, top_k=10):
    _validate_lengths(numerical_features, categorical_features)
    user_le = ENCODERS["user_id"]
    prod_le = ENCODERS["product_id"]
    user_id = _encode_or_unknown(user_le, user_id_raw)
    uv, pv = _vocab_limits()
    if not (0 <= user_id < uv):
        raise ValueError(f"Encoded user_id {user_id} out of range [0,{uv})")
    product_history_enc = _encode_history_raw(prod_le, product_history_raw)
    scores = []
    for raw in candidate_products_raw:
        pid = _encode_or_unknown(prod_le, raw)
        if 0 <= pid < pv:
            inputs = _np_inputs(user_id, pid, product_history_enc, time_diff_history, numerical_features, categorical_features)
            pred_prob = model.predict(inputs)[0][0]
            scores.append((raw, float(pred_prob)))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]
