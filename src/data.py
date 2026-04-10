import torch
from torch_geometric.datasets import QM9
from torch_geometric.loader import DataLoader

def load_data():
    dataset = QM9(root="data/QM9").shuffle()

    train_dataset = dataset[:100000]
    val_dataset   = dataset[100000:110000]
    test_dataset  = dataset[110000:]

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader   = DataLoader(val_dataset, batch_size=64)
    test_loader  = DataLoader(test_dataset, batch_size=64)

    return train_loader, val_loader, test_loader