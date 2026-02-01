import joblib
import os
import sklearn

model_path = r'c:\Users\MSI\OneDrive\Desktop\Customer_Purchase_Prediction_Report\models\random_forest_with_cluster.pkl'

try:
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        print(f"Model loaded successfully: {type(model)}")
        if hasattr(model, 'n_features_in_'):
            print(f"Number of features expected: {model.n_features_in_}")
        else:
            print("Model does not have 'n_features_in_' attribute.")
            
        if hasattr(model, 'feature_names_in_'):
            print(f"Feature names: {model.feature_names_in_}")
        else:
            print("Model does not have 'feature_names_in_' attribute.")
    else:
        print(f"Model file not found at {model_path}")
except Exception as e:
    print(f"Error loading model: {e}")
