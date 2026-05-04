import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Sample dataset
data = {
    'amount': [100, 5000, 200, 10000, 150, 7000],
    'time': [1, 23, 5, 2, 12, 1],
    'location': [1, 0, 1, 0, 1, 0],
    'is_fraud': [0, 1, 0, 1, 0, 1]
}

df = pd.DataFrame(data)

# Features and target
X = df[['amount', 'time', 'location']]
y = df['is_fraud']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = LogisticRegression()
model.fit(X_train, y_train)

# Prediction
amt = float(input("Enter amount: "))
time = int(input("Enter time (0-23): "))
loc = int(input("Known location? (1-Yes, 0-No): "))

pred = model.predict([[amt, time, loc]])

if pred[0] == 1:
    print("Fraud Transaction")
else:
    print("Genuine Transaction")
