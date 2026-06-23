import json
import joblib
import numpy as np
import yfinance as yf
import tensorflow as tf

class StockPredictor:
    def __init__(self, model_path='model/model.keras', scaler_path='model/scaler.pkl',
                 config_path='model/config.json'):
        self.model = tf.keras.models.load_model(model_path)
        self.scaler = joblib.load(scaler_path)
        with open(config_path, 'r') as f:
            self.config = json.load(f)

    def predict(self, ticker, days_ahead=7):
        seq_length = self.config['sequence_length']
        df = yf.download(ticker, period='6mo', progress=False)
        if df.empty:
            return {'error': f'No data for ticker {ticker}'}

        prices = df['Close'].values.reshape(-1, 1)
        if len(prices) < seq_length:
            return {'error': f'Need at least {seq_length} days of data, got {len(prices)}'}

        recent = prices[-seq_length:]
        recent_scaled = self.scaler.transform(recent)

        predictions = []
        current_sequence = recent_scaled.copy()

        for _ in range(days_ahead):
            input_seq = current_sequence.reshape(1, seq_length, 1)
            next_scaled = self.model.predict(input_seq, verbose=0)[0][0]
            next_price = float(self.scaler.inverse_transform([[next_scaled]])[0][0])
            predictions.append(round(next_price, 2))
            current_sequence = np.append(current_sequence[1:], [[next_scaled]], axis=0)

        historical = [
            {'date': str(df.index[i].date()), 'price': round(float(prices[i][0]), 2)}
            for i in range(-30, 0)
        ]

        return {
            'ticker': ticker,
            'historical': historical,
            'predictions': predictions,
            'model_metrics': {
                'mae': round(self.config['mae'], 2),
                'mape': round(self.config['mape'], 2),
                'directional_accuracy': round(self.config['directional_accuracy'], 1),
            },
            'disclaimer': 'This is an educational tool, not financial advice. Predictions are based only on historical price patterns and cannot account for news, earnings, or market shocks.'
        }