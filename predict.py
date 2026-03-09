import torch
from model import GAT
from dataset import AMLtoGraph

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load dataset
dataset = AMLtoGraph('c:/Users/adity/Desktop/Hackathons/Idea 2.0/Traxo/TraxoModel/data')
data = dataset[0].to(device)

# Load model
model = GAT(in_channels=data.num_features, hidden_channels=8, out_channels=1, heads=4)
model.load_state_dict(torch.load('traxo_model.pth', weights_only=True))
model = model.to(device)
model.eval()

# Make predictions
with torch.no_grad():
    predictions = model(data.x, data.edge_index, data.edge_attr)
    suspicious = (predictions > 0.5).float()
    
    print(f"Total accounts: {len(predictions)}")
    print(f"Suspicious accounts detected: {suspicious.sum().item()}")
    print(f"Percentage: {(suspicious.sum().item() / len(predictions) * 100):.2f}%")
    
    # Show top 10 most suspicious accounts
    scores, indices = torch.topk(predictions.squeeze(), 10)
    print("\nTop 10 most suspicious accounts:")
    for i, (idx, score) in enumerate(zip(indices, scores)):
        print(f"{i+1}. Account {idx.item()}: Risk Score {score.item():.4f}")
