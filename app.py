from flask import Flask, request, jsonify
import torch
from model import GAT
from dataset import AMLtoGraph

app = Flask(__name__)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
dataset = AMLtoGraph('c:/Users/adity/Desktop/Hackathons/Idea 2.0/Traxo/TraxoModel/data')
data = dataset[0].to(device)

model = GAT(in_channels=data.num_features, hidden_channels=8, out_channels=1, heads=4)
model.load_state_dict(torch.load('traxo_model.pth', weights_only=True))
model = model.to(device)
model.eval()

@app.route('/predict', methods=['GET'])
def predict():
    with torch.no_grad():
        predictions = model(data.x, data.edge_index, data.edge_attr)
        suspicious = (predictions > 0.5).float()
        
        return jsonify({
            'total_accounts': len(predictions),
            'suspicious_count': int(suspicious.sum().item()),
            'percentage': float(suspicious.sum().item() / len(predictions) * 100)
        })

@app.route('/top_suspicious', methods=['GET'])
def top_suspicious():
    n = int(request.args.get('n', 10))
    with torch.no_grad():
        predictions = model(data.x, data.edge_index, data.edge_attr)
        scores, indices = torch.topk(predictions.squeeze(), n)
        
        results = [
            {'account_id': int(idx.item()), 'risk_score': float(score.item())}
            for idx, score in zip(indices, scores)
        ]
        return jsonify(results)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
