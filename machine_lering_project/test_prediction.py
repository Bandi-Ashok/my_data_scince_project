# test_prediction.py
from batch_predict import ReturnPredictor
import pandas as pd

# Create sample new orders
sample_orders = pd.DataFrame({
    'OrderID': [9999, 9998],
    'CustomerID': [123, 456],
    'ProductID': [1, 2],
    'Quantity': [2, 1],
    'PricePerUnit': [50.0, 100.0],
    'DiscountApplied': [0.2, 0.5],  # High discount on second
    'DeliveryTime_days': [3, 12],    # Long delivery on second
    'ProductCategory': ['Electronics', 'Clothing'],
    'PaymentMethod': ['Credit Card', 'PayPal'],
    'OrderStatus': ['Processing', 'Processing'],
    'CustomerLocation': ['NY', 'CA'],
    'CustomerSegment': ['Premium', 'Regular'],
    'OrderDate': ['2024-01-15', '2024-01-15']
})

# Predict
predictor = ReturnPredictor()
results = predictor.predict(sample_orders)
print(results[['OrderID', 'Predicted_Return', 'Return_Probability', 'Risk_Level']])