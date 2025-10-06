import torch
import torch.nn as nn
import torch.optim as optim
import math

epochs = 1000

# === 1. Dataset ===
dtl = {i: int(i % 2 == 0) for i in range(1,51)}

# Features: número, seno e cosseno
X = torch.tensor([[i, math.sin(i), math.cos(i)] for i in dtl.keys()], dtype=torch.float32)
y = torch.tensor(list(dtl.values()), dtype=torch.float32).unsqueeze(1)

# === 2. Modelo ===
class FNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 16),
            nn.ReLU(),
            nn.Linear(16, 12),
            nn.ReLU(),
            nn.Linear(12, 8),
            nn.ReLU(),
            nn.Linear(8, 4),
            nn.ReLU(),
            nn.Linear(4, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x)

model = FNN()

# === 3. Perda e otimizador ===
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.005)

# === 4. Treinamento ===
for epoch in range(epochs):
    optimizer.zero_grad()
    outputs = model(X)
    loss = criterion(outputs, y)
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 500 == 0:
        print(f"Época [{epoch+1}/{epochs}] - Loss: {loss.item():.6f}")

# === 5. Avaliação ===
with torch.no_grad():
    probs = model(X)
    preds = (probs > 0.5).int()

    acertos = (preds == y.int()).sum().item()
    total = len(y)
    print(f"\nAcurácia: {acertos}/{total} = {acertos/total*100:.1f}%\n")

    for num, prob, pred in zip(range(1,51),
                               probs.squeeze().tolist(),
                               preds.squeeze().tolist()):
        print(f"{num:2d} -> prob_par={prob:.3f} -> {'Par' if pred==1 else 'Ímpar'}")
