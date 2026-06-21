from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

def train_regression_model(X_train, X_test, y_train, y_test):
    print("🏋️ Step 2: Training Linear Regression brain loop...")
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Evaluate model validation metrics
    predictions = model.predict(X_test)
    score = r2_score(y_test, predictions)
    print(f"📊 Model Training Complete. R² Accuracy Score: {score:.4f}")
    
    return model