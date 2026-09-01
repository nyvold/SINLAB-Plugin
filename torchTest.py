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
    
# for a, b in training_data_iterator:
#     print(f"a: {a}")
#     print(f"b: {b}")


device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")

# Define model
class TestNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28*28, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10)
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

model = TestNN().to(device)
print(model)

# en custom dataset class må implementere tre funksjoner, __init__m __len__ og __getitem__
# data kommer ikke alltid i sin siste prosesserte form som er nødvendig for trening
# av maskinlærings algoritmer, så man bruker transforms for å gjøre
# noen manipulasjoner på dataen for å gjøre den bedre for trening.


