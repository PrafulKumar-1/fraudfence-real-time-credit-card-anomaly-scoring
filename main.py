import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix
from datetime import datetime, timedelta

# Generate synthetic credit card transaction data
def generate_synthetic_data(n_samples=1000):
    np.random.seed(42)
    data = {
        'TransactionID': range(1, n_samples + 1),
        'UserID': np.random.randint(1, 101, n_samples),
        'TransactionAmount': np.random.normal(50, 20, n_samples),
        'TransactionTime': [datetime.now() - timedelta(days=i) for i in range(n_samples)],
        'Merchant': np.random.choice(['MerchantA', 'MerchantB', 'MerchantC', 'MerchantD'], n_samples),
        'Location': np.random.choice(['LocationX', 'LocationY', 'LocationZ'], n_samples),
        'IsFraud': np.random.choice([0, 0, 0, 0, 1], n_samples) # Simulate some fraud
    }
    return pd.DataFrame(data)

# Preprocess the data
def preprocess_data(df):
    df['TransactionTime'] = pd.to_datetime(df['TransactionTime'])
    df['TransactionHour'] = df['TransactionTime'].dt.hour
    df = pd.get_dummies(df, columns=['Merchant', 'Location'])
    df = df.drop('TransactionTime', axis=1)
    return df

# Train the Isolation Forest model
def train_model(df):
    X = df.drop(['TransactionID', 'UserID', 'IsFraud'], axis=1)
    y = df['IsFraud']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = IsolationForest(n_estimators=100, contamination=0.05, random_state=42) #contamination is the expected proportion of outliers
    model.fit(X_train)

    y_pred = model.predict(X_test)
    y_pred[y_pred == 1] = 0  # Normal
    y_pred[y_pred == -1] = 1 # Fraud

    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    return model, X_test, y_test

# Score a new transaction (real-time scoring)
def score_transaction(model, transaction_data):
    # Ensure transaction_data is a DataFrame
    transaction_df = pd.DataFrame([transaction_data])

    # Preprocess the transaction data (same as training data)
    transaction_df = preprocess_data(transaction_df)

    # Align columns with the training data (handle missing columns)
    X_train_columns = model.estimators_[0].feature_names_in_
    for col in X_train_columns:
        if col not in transaction_df.columns:
            transaction_df[col] = 0  # Add missing columns with 0

    transaction_df = transaction_df[X_train_columns]  # Ensure correct column order

    # Predict the anomaly score
    anomaly_score = model.decision_function(transaction_df)[0] # Higher score means less anomalous

    # Classify as fraud or not based on a threshold
    prediction = model.predict(transaction_df)[0]
    if prediction == 1:
        prediction_label = "Normal"
    else:
        prediction_label = "Fraud"

    return anomaly_score, prediction_label

# Main execution
if __name__ == "__main__":
    # 1. Generate synthetic data
    df = generate_synthetic_data()

    # 2. Preprocess the data
    df = preprocess_data(df)

    # 3. Train the model
    model, X_test, y_test = train_model(df.copy()) # Pass a copy to avoid modifying original df

    # 4. Simulate a new transaction
    new_transaction = {
        'TransactionID': 1001,
        'UserID': 50,
        'TransactionAmount': 150,
        'TransactionTime': datetime.now(),
        'Merchant': 'MerchantC',
        'Location': 'LocationZ',
        'IsFraud': 0 # Unknown at this point
    }

    # 5. Score the new transaction
    anomaly_score, prediction = score_transaction(model, new_transaction)

    print(f"\nNew Transaction Anomaly Score: {anomaly_score}")
    print(f"New Transaction Prediction: {prediction}")