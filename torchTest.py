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


# et nevralt nettverk er definert som en klasse,
# med lagene definert i konstruktøren (må også kalle på superklassen til nn pakken)
# med nn.sequential(inni her definerer man lag, så nn.linear(28*28, 512) også nn.Re.LU() for å loope gjennom det igjen)
# nn.flatten() for å putte inputen en og en sekvensielt for å prosessere alle datapunkter sekvensielt
# med softmax, skalerer man logits/verdiene i modellen til [0,1] for å distribuere modellens vektorer til sannsynligheter som summerer til 1, verdiene må summere til 1, hvis ikke er sannsynlighetene feil

# model parametre, her justerer man vekter og biases under trening, nn.Module pakken tracker dette
# og gjør parametrene tilgjengelig gjennom modellens parameters() eller named_parameters() metoder.

# autograd, eller automatic differentiation
# så den mest brukte algoritmen i maskinlæring er back propagation
# som justerer parametre (modellens vekter) basert på gradienten av
# loss funksjon med respekt til den gitte parameter
# for å compute disse gradientse, pytorch har en bakt inn
# differention engine kalt torch.autograd. den støtter automaskisk computation av gradients uansett computational graf.

# så for et nettverk, hvis vi har w og b som parametre,
# disse må vi optimalisere, det betyr at vi må compute
# gradients av loss funksjonen basert på de parametrene/vektene.
# for å gjøre det setter vi requires_grad=True på de tensorene
# en tensor (bare for å minne på) er pytorch sin core type, det e et multidimensjonalt array
# , altså en matrise. hvert eneste tall, vektor, tallmengde i pytorch er en såkalt tensor

# på en tensor, can du skru på requires_grad flagget med parameteren når du lager tensoren, 
# eller senere med funksjonen x.requires_grad_(True) der x er en tensor

# for å optimalisere vekter til parametre i et nevral nettverk
# , må vi regne ut derivasjonen av våres loss funksjon basert på parametrene-
# for å regne ut disse derivasjonene vi kaller på loss.backward(), 
# også henter vi verdiene med w.grad og b.grad hvis w og b er parametre

# vi kan bare få grad verdien fra løvnoder av computational grafen,
# som har requires_grad flagget skrudd på (True), for alle andre noder
# i computational grafen er ikke gradienten tilgjengelig :/

# vi kan bare utføre gradient regningen med bruk av backward()
# en gang på en gitt grad, for ytelses grunner.
# hvis vi er nødt til å bruke backward() flere ganger på en gitt graf
# må vi passe retain_graph(True) til backward() kallet

