# test_api.py
import requests
import json

# Test single prediction
order = {
    "OrderID": 9999,
    "CustomerID": 123,
    "ProductID": 1,
    "Quantity": 2,
    "PricePerUnit": 50.0,
    "DiscountApplied": 0.3,
    "DeliveryTime_days": 10,
    "ProductCategory": "Electronics",
    "PaymentMethod": "Credit Card",
    "OrderStatus": "Processing",
    "CustomerLocation": "NY",
    "CustomerSegment": "Premium",
    "OrderDate": "2024-01-15"
}

response = requests.post('http://localhost:5000/predict', json=order)
print(response.json())