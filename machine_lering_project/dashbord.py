# dashboard.py
import streamlit as st
import pandas as pd
import joblib
import pickle
import plotly.express as px

# Load model
@st.cache_resource
def load_model():
    model = joblib.load('return_prediction_model.pkl')
    with open('feature_columns.pkl', 'rb') as f:
        features = pickle.load(f)
    return model, features

model, features = load_model()

st.title("Order Return Prediction System")
st.markdown("Predict which orders are likely to be returned")

# Sidebar for input
st.sidebar.header("Order Details")

# Create input form
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        order_id = st.number_input("Order ID", min_value=1)
        customer_id = st.number_input("Customer ID", min_value=1)
        product_id = st.number_input("Product ID", min_value=1)
        quantity = st.number_input("Quantity", min_value=1, value=1)
        price = st.number_input("Price Per Unit", min_value=0.01, value=10.0)
    
    with col2:
        discount = st.slider("Discount Applied", 0.0, 1.0, 0.0)
        delivery_days = st.number_input("Delivery Time (days)", min_value=0, value=5)
        category = st.selectbox("Product Category", ["Electronics", "Clothing", "Books", "Home", "Sports"])
        payment = st.selectbox("Payment Method", ["Credit Card", "Debit Card", "PayPal", "Cash"])
    
    submitted = st.form_submit_button("Predict Return Risk")

if submitted:
    # Create input dataframe
    input_data = pd.DataFrame({
        'OrderID': [order_id],
        'CustomerID': [customer_id],
        'ProductID': [product_id],
        'Quantity': [quantity],
        'PricePerUnit': [price],
        'DiscountApplied': [discount],
        'DeliveryTime_days': [delivery_days],
        'ProductCategory': [category],
        'PaymentMethod': [payment],
        'OrderDate': [pd.Timestamp.now()]
    })
    
    # Preprocess (simplified)
    # In practice, you'd call your preprocessing function
    
    # Predict
    # prediction = model.predict(preprocessed_data)
    # probability = model.predict_proba(preprocessed_data)[0][1]
    
    # For demo
    probability = 0.75 if discount > 0.3 else 0.25
    prediction = 1 if probability > 0.5 else 0
    
    # Display results
    st.subheader("Prediction Results")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Return Probability", f"{probability:.1%}")
    with col2:
        st.metric("Prediction", "RETURN" if prediction == 1 else "KEEP")
    with col3:
        risk = "🔴 HIGH" if probability > 0.7 else "🟡 MEDIUM" if probability > 0.3 else "🟢 LOW"
        st.metric("Risk Level", risk)
    
    # Gauge chart
    fig = px.bar(x=[probability], y=["Risk"], orientation='h', 
                 range_x=[0,1], title="Return Risk Score")
    st.plotly_chart(fig)
    
    # Recommendations
    st.subheader("Recommendations")
    if probability > 0.7:
        st.error("⚠️ HIGH RISK: Flag this order for additional review before shipping")
    elif probability > 0.3:
        st.warning("⚠️ MEDIUM RISK: Consider contacting customer to confirm order details")
    else:
        st.success("✅ LOW RISK: Proceed with normal processing")