from sklearn.model_selection import train_test_split
from sklearn.datasets import make_circles
import matplotlib.pyplot as plt
from torch import nn
import pandas as pd
import torch

n_samples = 100
X, y = make_circles(n_samples, noise=0.1, factor=0.5, random_state=42)

df = pd.DataFrame({
    "X1": X[:, 0],
    "X2": X[:, 1],
    "Label": y,
})

#print(df.head())

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y,
    cmap=plt.cm.RdYlBu
)
#plt.show()

X = torch.from_numpy(X)
y = torch.from_numpy(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, 
    y,
    test_size=0.2,
    random_state=42
)

device = "cuda" if torch.cuda.is_available() else "cpu"

class circle_model(nn.Module):
     def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(in_features=2, out_features=5)
        self.layer2 = nn.Linear(in_features=5, out_features=1)
     def forward(self, x):
        return  self.layer2(self.layer1(x))

model2 = circle_model().to(device)

