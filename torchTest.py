import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

x = torch.rand(1, 5)
print(x)

training_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
)

BATCH_SIZE = 64

training_data_iterator = DataLoader(training_data, batch_size=BATCH_SIZE)
# for l in training_data_iterator:
#     for p in l:
#         print(p)
    
for a, b in training_data_iterator:
    print(f"a: {a}")
    print(f"b: {b}")
