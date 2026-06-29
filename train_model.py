import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split,GridSearchCV, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Load dataset
df = pd.read_csv("data/IBM_Churn.csv")

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Convert string data into integer
df['gender'] = df['gender'].astype('category').cat.codes
df['Partner'] = df['Partner'].astype('category').cat.codes
df['Dependents'] = df['Dependents'].astype('category').cat.codes
df['PhoneService'] = df['PhoneService'].astype('category').cat.codes
df['MultipleLines'] = df['MultipleLines'].astype('category').cat.codes
df['InternetService'] = df['InternetService'].astype('category').cat.codes
df['OnlineSecurity'] = df['OnlineSecurity'].astype('category').cat.codes
df['OnlineBackup'] = df['OnlineBackup'].astype('category').cat.codes
df['DeviceProtection'] = df['DeviceProtection'].astype('category').cat.codes
df['TechSupport'] = df['TechSupport'].astype('category').cat.codes
df['StreamingTV'] = df['StreamingTV'].astype('category').cat.codes
df['StreamingMovies'] = df['StreamingMovies'].astype('category').cat.codes
#df['Contract'] = df['Contract'].astype('category').cat.codes
df['PaperlessBilling'] = df['PaperlessBilling'].astype('category').cat.codes
df['PaymentMethod'] = df['PaymentMethod'].astype('category').cat.codes
#Note: This assign codes alphabetically.
#gender: Female=0, Male=1
#Partner: No=0, Yes=1
#Dependents: No=0, Yes=1
#PhoneService: No=0, Yes=1
#MultipleLines: No=0, No phone service=1, Yes=2
#InternetService: DSL=0, Fibre optic=1, No=2
#OnlineSecurity: No=0, No Internet Service=1, Yes=2
#OnlineBackup: No=0, No Internet Service=1, Yes=2
#DeviceProtection: No=0, No Internet Service=1, Yes=2
#TechSupport: No=0, No Internet Service=1, Yes=2
#StreamingTV: No=0, No Internet Service=1, Yes=2
#StreamingMovies: No=0, No Internet Service=1, Yes=2
#Contract: Monthly=0, 1 year=1, 2 year=2
#PaperlessBilling: No=0, Yes=1
#PaymentMethod: Bank transfer=0, Credit card=1, Electronic check=2, Mailed check=3

# Remove missing values
df = df.dropna()

# Define features and target
X = df[["tenure","Contract","MonthlyCharges","TotalCharges"]]
y = df["Churn"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.3,random_state=42
)

print("Training samples:",len(X_train))
print("Testing samples:",len(X_test))

# Model pipeline
categorical_features = ["Contract"]
preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train model
model.fit(X_train,y_train)
y_pred = model.predict(X_test)

# Evaluate model
#predictions = model.predict(X_test)
#mae = mean_absolute_error(y_test,predictions)
#print("Model Mean Absolute Error:",mae)

print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\n🧾 Classification Report:\n", classification_report(y_test, y_pred))

# Save model
joblib.dump(model,"models/churn_model.pkl")
print("Model saved successfully.")
