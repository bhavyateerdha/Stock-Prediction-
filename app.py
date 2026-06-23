from flask import Flask, render_template, request, jsonify
from predictor import StockPredictor

app = Flask(__name__)
predictor = StockPredictor()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    ticker = request.json.get('ticker', '').strip().upper()
    if not ticker:
        return jsonify({'error': 'Ticker required'}), 400
    result = predictor.predict(ticker)
    if 'error' in result:
        return jsonify(result), 400
    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True, port=5000)