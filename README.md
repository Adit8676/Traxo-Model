# Traxo - Anti Money Laundering Detection System

AI-powered financial transaction monitoring system using Graph Neural Networks to detect suspicious money laundering activities.

## Features

- **Graph Attention Network (GAT)** for transaction pattern analysis
- **Real-time prediction** on financial transactions
- **REST API** for easy integration
- **78.5% accuracy** on validation data

## Technology Stack

- PyTorch & PyTorch Geometric
- Graph Attention Networks (GAT)
- Flask API
- Python 3.13

## Dataset

IBM Transactions for Anti Money Laundering (AML)
- 5+ million transactions
- 500K+ accounts
- Multiple currencies and payment formats

## Installation

```bash
pip install torch torch_geometric pandas scikit-learn numpy flask
```

## Usage

### Train the Model
```bash
python train.py
```

### Make Predictions
```bash
python predict.py
```

### Run API Server
```bash
python app.py
```

API Endpoints:
- `GET /predict` - Overall statistics
- `GET /top_suspicious?n=10` - Top N suspicious accounts

## Model Architecture

- Input: Node features (31 dimensions)
- Hidden: 16 channels with 8 attention heads
- Output: Binary classification (suspicious/normal)
- Loss: Binary Cross Entropy
- Optimizer: Adam (lr=0.001, weight_decay=5e-4)

## Results

- Training Loss: Converged
- Validation Accuracy: 78.5%
- Suspicious Accounts Detected: 37.17%

## Project Structure

```
TraxoModel/
├── data/
│   ├── raw/          # Raw CSV files
│   └── processed/    # Processed graph data
├── model.py          # GAT model definition
├── dataset.py        # Data preprocessing
├── train.py          # Training script
├── predict.py        # Inference script
├── app.py            # Flask API
└── traxo_model.pth   # Trained model
```

## Future Improvements

- Increase training epochs for better accuracy
- Add transaction visualization
- Implement real-time monitoring
- Deploy to cloud platform
