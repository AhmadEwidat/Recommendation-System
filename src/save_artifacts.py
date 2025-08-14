import joblib

def save_all(model, encoders, scaler, train_df):
    print("\nStep 9: Saving final model and preprocessing tools...")
    model_path = 'final_recommendation_model.keras'
    model.save(model_path)
    print(f"Model saved to {model_path}")
    joblib.dump(encoders, 'encoders.joblib')
    print("Encoders saved to encoders.joblib")
    joblib.dump(scaler, 'scaler.joblib')
    print("Scaler saved to scaler.joblib")
    training_cols = train_df.drop('label', axis=1).columns
    joblib.dump(training_cols, 'training_columns.joblib')
    print("Training columns saved to training_columns.joblib")
