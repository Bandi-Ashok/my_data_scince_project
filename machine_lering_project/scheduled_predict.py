# scheduled_predict.py
import pandas as pd
import joblib
from datetime import datetime, timedelta
import sqlalchemy
import logging

logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(levelname)s - %(message)s')

class AutomatedPredictor:
    def __init__(self):
        self.model = joblib.load('return_prediction_model.pkl')
        self.engine = sqlalchemy.create_engine('mssql+pyodbc://localhost/EcommerceDW?driver=ODBC+Driver+17+for+SQL+Server')
        
    def get_new_orders(self):
        """Fetch orders that haven't been scored yet"""
        query = """
        SELECT * FROM Orders 
        WHERE IsScored = 0 
        AND OrderDate >= DATEADD(day, -1, GETDATE())
        """
        return pd.read_sql(query, self.engine)
    
    def save_predictions(self, predictions):
        """Save predictions back to database"""
        predictions.to_sql('OrderPredictions', self.engine, 
                          if_exists='append', index=False)
        
        # Update orders as scored
        order_ids = predictions['OrderID'].tolist()
        update_query = f"""
        UPDATE Orders 
        SET IsScored = 1, 
            PredictionDate = GETDATE(),
            ReturnProbability = predictions.ReturnProbability
        FROM Orders o
        JOIN predictions ON o.OrderID = predictions.OrderID
        """
        self.engine.execute(update_query)
    
    def run_predictions(self):
        """Main prediction pipeline"""
        try:
            # Get new orders
            new_orders = self.get_new_orders()
            
            if len(new_orders) > 0:
                logging.info(f"Scoring {len(new_orders)} new orders")
                
                # Make predictions
                X = self.preprocess(new_orders)
                probabilities = self.model.predict_proba(X)[:, 1]
                
                # Prepare results
                predictions = new_orders[['OrderID']].copy()
                predictions['ReturnProbability'] = probabilities
                predictions['IsPredictedReturn'] = (probabilities > 0.5).astype(int)
                predictions['RiskLevel'] = pd.cut(probabilities, 
                                                 bins=[0, 0.3, 0.7, 1],
                                                 labels=['Low', 'Medium', 'High'])
                
                # Save to database
                self.save_predictions(predictions)
                
                # Send alerts for high-risk orders
                high_risk = predictions[predictions['RiskLevel'] == 'High']
                if len(high_risk) > 0:
                    self.send_alert(high_risk)
                    
                logging.info(f"Successfully scored {len(predictions)} orders")
                
            else:
                logging.info("No new orders to score")
                
        except Exception as e:
            logging.error(f"Prediction failed: {str(e)}")
    
    def send_alert(self, high_risk_orders):
        """Send email or notification for high-risk orders"""
        # Implementation depends on your notification system
        # Could be email, Slack, Teams, etc.
        logging.warning(f"High-risk orders found: {len(high_risk_orders)}")
        # Send email here if configured

if __name__ == "__main__":
    predictor = AutomatedPredictor()
    predictor.run_predictions()