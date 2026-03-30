import pandas as pd
import joblib
import pickle
import numpy as np
from datetime import datetime

class ReturnPredictor:
    def __init__(self, model_path='return_prediction_model.pkl', 
                 features_path='feature_columns.pkl'):
        """Load the trained model and required artifacts"""
        self.model = joblib.load(model_path)
        with open(features_path, 'rb') as f:
            self.feature_columns = pickle.load(f)
        
    def preprocess_data(self, df):
        """Apply same preprocessing as training"""
        # Create a copy to avoid modifying original
        df_processed = df.copy()
        
        # Convert OrderDate to datetime if not already
        if 'OrderDate' in df_processed.columns:
            df_processed['OrderDate'] = pd.to_datetime(df_processed['OrderDate'])
            
            # Add engineered features
            df_processed['OrderDayOfWeek'] = df_processed['OrderDate'].dt.dayofweek
            df_processed['IsWeekend'] = (df_processed['OrderDayOfWeek'] >= 5).astype(int)
            df_processed['OrderMonth'] = df_processed['OrderDate'].dt.month
            df_processed['OrderQuarter'] = df_processed['OrderDate'].dt.quarter
        
        # Add discount amount
        if 'DiscountApplied' in df_processed.columns and 'PricePerUnit' in df_processed.columns:
            df_processed['DiscountAmount'] = df_processed['DiscountApplied'] * df_processed['PricePerUnit']
        
        # Create delivery time groups
        if 'DeliveryTime_days' in df_processed.columns:
            df_processed['DeliveryTimeGroup'] = pd.cut(
                df_processed['DeliveryTime_days'], 
                bins=[0, 3, 7, 14, 100], 
                labels=['Fast', 'Normal', 'Slow', 'VerySlow']
            )
        
        # One-hot encode categorical variables
        categorical_cols = ['ProductCategory', 'PaymentMethod', 'OrderStatus', 
                           'CustomerLocation', 'CustomerSegment', 'DeliveryTimeGroup']
        
        for col in categorical_cols:
            if col in df_processed.columns:
                dummies = pd.get_dummies(df_processed[col], prefix=col, drop_first=True)
                df_processed = pd.concat([df_processed, dummies], axis=1)
        
        # Ensure all required features are present
        for feature in self.feature_columns:
            if feature not in df_processed.columns:
                df_processed[feature] = 0
        
        # Select only the features used in training
        return df_processed[self.feature_columns]
    
    def predict(self, df, return_probability=True):
        """Make predictions on new data"""
        # Preprocess
        X = self.preprocess_data(df)
        
        # Make predictions
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)
        
        # Create results dataframe
        results = df.copy()
        results['Predicted_Return'] = predictions
        results['Return_Probability'] = probabilities[:, 1]  # Probability of return
        results['Risk_Level'] = pd.cut(
            results['Return_Probability'], 
            bins=[0, 0.3, 0.7, 1], 
            labels=['Low', 'Medium', 'High']
        )
        
        return results

# Example usage
if __name__ == "__main__":
    # Initialize predictor
    predictor = ReturnPredictor()
    
    # Load new orders to predict
    new_orders = pd.read_csv('new_orders.csv')
    
    # Make predictions
    predictions = predictor.predict(new_orders)
    
    # Save results
    predictions.to_csv('predictions_output.csv', index=False)
    
    # Display high-risk orders
    high_risk = predictions[predictions['Risk_Level'] == 'High']
    print(f"High-risk orders: {len(high_risk)}")
    print(high_risk[['OrderID', 'CustomerID', 'Return_Probability']].head())
    
    # Save high-risk orders separately for review
    high_risk.to_csv('high_risk_orders.csv', index=False)