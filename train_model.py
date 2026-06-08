import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
import os

# Load Dataset
df = pd.read_csv('dataset/data.csv')

# Remove unwanted columns
df.drop(['id', 'Unnamed: 32'], axis=1, inplace=True)

# Encode diagnosis column
le = LabelEncoder()
df['diagnosis'] = le.fit_transform(df['diagnosis'])

# Use only the features present in the form
selected_features = [
    'radius_mean',
    'texture_mean',
    'perimeter_mean',
    'area_mean',
    'smoothness_mean',
    'compactness_mean'
]

X = df[selected_features]
y = df['diagnosis']

# Scale Features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = LogisticRegression(max_iter=5000)
model.fit(X_train, y_train)

# Evaluate Model
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("Number of Features:", X.shape[1])
print("Accuracy:", accuracy)

# Create models folder if not exists
os.makedirs("models", exist_ok=True)

# Save Model and Scaler
joblib.dump(model, "models/breast_cancer_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Model Saved Successfully!")