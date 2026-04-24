import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
INPUT_DIM = 1
HIDDEN_DIM = 64
OUTPUT_DIM = 1
TRAIN_RANGE = (-3.0, 3.0)
NUM_TRAIN_SAMPLES = 1000
BATCH_SIZE = 32
EPOCHS = 500
LEARNING_RATE = 1e-3
NUM_SAMPLES = 100
