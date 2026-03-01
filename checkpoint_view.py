import pprint

import torch

checkpoint = torch.load('SEED_jointly_checkpoint/checkpoint_1.pkl')
print("Checkpoint keys:", checkpoint.keys())
print("\nModel state dict keys:")
pprint.pprint(list(checkpoint['model'].keys()))
print(f"\nBest Accuracy: {checkpoint['ACC']:.4f} at Epoch {checkpoint['epoch']}")