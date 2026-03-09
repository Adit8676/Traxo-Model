import torch
import json
from model import GAT
from dataset import AMLtoGraph

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

dataset = AMLtoGraph('c:/Users/adity/Desktop/Hackathons/Idea 2.0/Traxo/TraxoModel/data')
data = dataset[0].to(device)

model = GAT(in_channels=data.num_features, hidden_channels=8, out_channels=1, heads=4)
model.load_state_dict(torch.load('traxo_model.pth', weights_only=True))
model = model.to(device)
model.eval()

with torch.no_grad():
    predictions = model(data.x, data.edge_index, data.edge_attr)
    
    # Get top 50 suspicious accounts for visualization
    scores, indices = torch.topk(predictions.squeeze(), 50)
    
    # Build nodes
    nodes = []
    for idx, score in zip(indices, scores):
        nodes.append({
            'id': int(idx.item()),
            'label': f'Account {idx.item()}',
            'riskScore': float(score.item()),
            'color': '#ff4444' if score > 0.7 else '#ffaa44' if score > 0.5 else '#44ff44'
        })
    
    # Build edges (transactions between suspicious accounts)
    edges = []
    suspicious_ids = set(indices.tolist())
    edge_index = data.edge_index.cpu()
    
    for i in range(min(1000, edge_index.shape[1])):
        src = int(edge_index[0][i].item())
        dst = int(edge_index[1][i].item())
        
        if src in suspicious_ids and dst in suspicious_ids:
            edges.append({
                'from': src,
                'to': dst
            })
    
    graph_data = {
        'nodes': nodes,
        'edges': edges[:200]  # Limit edges for performance
    }
    
    print(json.dumps(graph_data))
