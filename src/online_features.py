import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from .custom_layers import TimeDecayAttentionLayer
from .db import engine
from .fe_pipeline import MAX_SEQ_LENGTH

model = tf.keras.models.load_model("final_recommendation_model.keras", custom_objects={"TimeDecayAttentionLayer": TimeDecayAttentionLayer})
encoders = joblib.load("encoders.joblib")
training_columns = joblib.load("training_columns.joblib")
price_scaler = joblib.load("price_scaler.joblib")
try:
    aux_scalers = joblib.load("aux_scalers.joblib")
except:
    aux_scalers = {}

cat_cols = [c for c in training_columns if c.startswith(("gender_","type_","cat_"))]

def scale_price_value(price):
    return float(price_scaler.transform(pd.DataFrame({"price":[price]}))[0][0])

def encode_with_unknown(encoder, value):
    s = str(value)
    if s in encoder.classes_:
        return int(encoder.transform([s])[0])
    return int(encoder.transform(['unknown'])[0])

def get_user_gender(user_id):
    df = pd.read_sql("SELECT gender FROM User WHERE user_id = %(uid)s", engine, params={"uid": user_id})
    if df.empty:
        return None
    return df.iloc[0]['gender']

def get_user_history(user_id):
    q = """
    SELECT product_id, DATE(behavior_time) AS d
    FROM Behavior
    WHERE user_id = %(uid)s
    ORDER BY behavior_time ASC
    """
    hist = pd.read_sql(q, engine, params={"uid": user_id})
    if hist.empty:
        return [], []
    hist['d'] = pd.to_datetime(hist['d'])
    hist['ts'] = (hist['d'] - hist['d'].min()).dt.days
    products = hist['product_id'].tolist()
    ts = hist['ts'].tolist()
    return products, ts

def build_history_inputs(products, ts):
    if not products:
        ph = [[0]*MAX_SEQ_LENGTH]
        td = [[0]*MAX_SEQ_LENGTH]
        return np.array(ph), np.array(td, dtype='float32')
    current_ts = (max(ts) if ts else 0) + 1
    diffs = [current_ts - t for t in ts]
    enc = encoders['product_id']
    enc_products = [encode_with_unknown(enc, p) for p in products]
    ph = pad_sequences([enc_products], maxlen=MAX_SEQ_LENGTH, padding='post', truncating='pre')
    td = pad_sequences([diffs], maxlen=MAX_SEQ_LENGTH, padding='post', truncating='pre', dtype='float32')
    return ph, td

def get_candidates(limit):
    q = """
    SELECT p.product_id, p.price, p.type, p.category
    FROM Product p
    LIMIT %(lim)s
    """
    df = pd.read_sql(q, engine, params={"lim": int(limit)})
    return df

def categorical_vector(user_gender, prod_type, prod_cat):
    vec = np.zeros((len(cat_cols),), dtype='float32')
    for n in [f"gender_{user_gender}", f"type_{prod_type}", f"cat_{prod_cat}"]:
        try:
            idx = cat_cols.index(n)
            vec[idx] = 1.0
        except ValueError:
            pass
    return vec

def compute_online_adv(user_id, product_id, ts):
    try:
        pop = pd.read_sql("SELECT COUNT(*) AS c FROM Behavior WHERE product_id = %(pid)s", engine, params={"pid": int(product_id)}).iloc[0]['c']
    except:
        pop = 0
    try:
        act = pd.read_sql("SELECT COUNT(*) AS c FROM Behavior WHERE user_id = %(uid)s", engine, params={"uid": int(user_id)}).iloc[0]['c']
    except:
        act = 0
    last_diff = 0
    if ts:
        current_ts = max(ts) + 1
        last_diff = current_ts - max(ts)
    vals = {
        'product_popularity': np.log1p(max(0, int(pop))),
        'user_activity': np.log1p(max(0, int(act))),
        'recency': np.log1p(max(0, int(last_diff)))
    }
    for k in list(vals.keys()):
        sc = aux_scalers.get(k)
        if sc is not None:
            vals[k] = float(sc.transform(np.array(vals[k]).reshape(-1,1))[0][0])
        else:
            vals[k] = 0.0
    return vals

def recommend_for_user(user_id_raw, top_k=10, candidate_limit=200):
    user_gender = get_user_gender(user_id_raw) or 'male'
    hist_products, ts = get_user_history(user_id_raw)
    ph, td = build_history_inputs(hist_products, ts)
    candidates = get_candidates(candidate_limit)
    user_enc = encode_with_unknown(encoders['user_id'], user_id_raw)
    user_arr = np.array([[user_enc]])
    recs = []
    now = pd.Timestamp.now()
    hour_sin = np.sin(2*np.pi*now.hour/24.0)
    hour_cos = np.cos(2*np.pi*now.hour/24.0)
    day_sin = np.sin(2*np.pi*now.dayofweek/7.0)
    day_cos = np.cos(2*np.pi*now.dayofweek/7.0)
    for _, row in candidates.iterrows():
        pid = int(row['product_id'])
        p_enc = encode_with_unknown(encoders['product_id'], pid)
        price = float(row['price'])
        ptype = str(row['type'])
        pcat = str(row['category'])
        price_scaled = scale_price_value(price)
        adv = compute_online_adv(user_id_raw, pid, ts)
        numerical = np.array([[price_scaled, hour_sin, hour_cos, day_sin, day_cos, adv['product_popularity'], adv['user_activity'], adv['recency']]], dtype='float32')
        cat_vec = categorical_vector(user_gender, ptype, pcat).reshape(1, -1)
        input_dict = {
            'user_id': user_arr,
            'product_id': np.array([[p_enc]]),
            'product_history': ph,
            'time_diff_history': td,
            'numerical_features': numerical,
            'categorical_features': cat_vec
        }
        prob = float(model.predict(input_dict, verbose=0)[0][0])
        recs.append((pid, prob))
    recs.sort(key=lambda x: x[1], reverse=True)
    top = recs[:top_k]
    if not top:
        return []
    ids_sql = ",".join(str(i) for i, _ in top)
    info = pd.read_sql(f"SELECT product_id, name AS product_name, category FROM Product WHERE product_id IN ({ids_sql})", engine)
    info_map = {int(r.product_id): (r.product_name, r.category) for _, r in info.iterrows()}
    results = []
    for pid, score in top:
        name, cat = info_map.get(int(pid), ("", ""))
        results.append({"product_id": int(pid), "product_name": name, "category": cat, "score": float(score)})
    return results
