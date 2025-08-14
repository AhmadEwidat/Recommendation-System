import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.sequence import pad_sequences
from .callbacks import DelayedEarlyStopping

def prepare_input_dict_with_time(df, history_padded, time_diff_padded):
    return {
        'user_id': df['user_id_encoded'],
        'product_id': df['product_id_encoded'],
        'product_history': history_padded,
        'time_diff_history': time_diff_padded,
        'numerical_features': df[['price_scaled', 'hour_sin', 'hour_cos', 'day_sin', 'day_cos', 'product_popularity', 'user_activity', 'recency']],
        'categorical_features': df.filter(regex='gender_|type_|cat_')
    }

def split_and_train(train_df, MAX_SEQ_LENGTH, model):
    print("Step 7: Splitting data and starting training...")
    X_train_full, X_temp, y_train_full, y_temp = train_test_split(train_df, train_df['label'], test_size=0.3, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    X_train_history_padded = pad_sequences(X_train_full['product_history'], maxlen=MAX_SEQ_LENGTH, padding='post', truncating='pre')
    X_val_history_padded = pad_sequences(X_val['product_history'], maxlen=MAX_SEQ_LENGTH, padding='post', truncating='pre')
    X_test_history_padded = pad_sequences(X_test['product_history'], maxlen=MAX_SEQ_LENGTH, padding='post', truncating='pre')
    X_train_time_diff_padded = pad_sequences(X_train_full['time_diff_history'], maxlen=MAX_SEQ_LENGTH, padding='post', truncating='pre', dtype='float32')
    X_val_time_diff_padded = pad_sequences(X_val['time_diff_history'], maxlen=MAX_SEQ_LENGTH, padding='post', truncating='pre', dtype='float32')
    X_test_time_diff_padded = pad_sequences(X_test['time_diff_history'], maxlen=MAX_SEQ_LENGTH, padding='post', truncating='pre', dtype='float32')
    X_train_dict = prepare_input_dict_with_time(X_train_full, X_train_history_padded, X_train_time_diff_padded)
    X_val_dict = prepare_input_dict_with_time(X_val, X_val_history_padded, X_val_time_diff_padded)
    X_test_dict = prepare_input_dict_with_time(X_test, X_test_history_padded, X_test_time_diff_padded)
    early_stopping = DelayedEarlyStopping(start_epoch=50, patience=10, monitor='val_auc', mode='max', restore_best_weights=True, verbose=1)
    history = model.fit(X_train_dict, y_train_full, validation_data=(X_val_dict, y_val), epochs=100, batch_size=128, callbacks=[early_stopping], verbose=1)
    print("\nFinal evaluation on TEST set:")
    test_results = model.evaluate(X_test_dict, y_test, batch_size=128)
    print(f"Test Loss: {test_results[0]}, Test AUC: {test_results[1]}")
    return {
        "X_test_dict": X_test_dict,
        "y_test": y_test,
        "history": history,
        "test_results": test_results
    }
