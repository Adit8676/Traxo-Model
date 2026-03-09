import torch
from model import GAT
from dataset import AMLtoGraph
import torch_geometric.transforms as T

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
dataset = AMLtoGraph('c:/Users/adity/Desktop/Hackathons/Idea 2.0/Traxo/TraxoModel/data')
data = dataset[0]
epoch = 10

model = GAT(in_channels=data.num_features, hidden_channels=8, out_channels=1, heads=4)
model = model.to(device)
data = data.to(device)
criterion = torch.nn.BCELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.0001)

split = T.RandomNodeSplit(split='train_rest', num_val=0.1, num_test=0)
data = split(data)

for i in range(epoch):
    model.train()
    optimizer.zero_grad()
    pred = model(data.x, data.edge_index, data.edge_attr)
    loss = criterion(pred[data.train_mask], data.y[data.train_mask].unsqueeze(1))
    loss.backward()
    optimizer.step()
    
    if i % 10 == 0:
        print(f"Epoch: {i:03d}, Loss: {loss:.4f}")
        model.eval()
        with torch.no_grad():
            pred = model(data.x, data.edge_index, data.edge_attr)
            pred_val = (pred[data.val_mask] > 0.5).float()
            correct = (pred_val == data.y[data.val_mask].unsqueeze(1)).sum().item()
            acc = correct / data.val_mask.sum().item()
            print(f'Accuracy: {acc:.4f}')

torch.save(model.state_dict(), 'traxo_model.pth')
print('Model saved as traxo_model.pth')

