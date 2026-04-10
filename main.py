from src.data import load_data
#from src.model import MPNN
from src.train import train
from src.model import DistanceMPNN

# Load data
train_loader, val_loader, test_loader = load_data()

# Get input size
sample = next(iter(train_loader))
input_dim = sample.x.shape[1]

# Model
model = DistanceMPNN(input_dim)

# Train
train(model, train_loader, val_loader)