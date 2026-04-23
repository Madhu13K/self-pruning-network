import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader

from model import PrunableNet
from utils import sparsity_loss, calculate_sparsity, evaluate


# 🔥 Generate synthetic data (NO DOWNLOAD)
def get_fake_data(num_samples=500):
    X = torch.randn(num_samples, 3, 32, 32)   # fake images
    y = torch.randint(0, 10, (num_samples,))  # fake labels (10 classes)

    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    return loader


def plot_gates(model):
    all_gates = []

    for g in model.get_all_gates():
        all_gates.extend(g.detach().cpu().numpy().flatten())

    plt.hist(all_gates, bins=50)
    plt.title("Gate Distribution")
    plt.xlabel("Gate Value")
    plt.ylabel("Frequency")
    plt.savefig("gate_distribution.png")
    plt.close()


def train_model(lambda_sparse):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 🔥 Use fake data instead of CIFAR
    trainloader = get_fake_data(500)
    testloader = get_fake_data(200)

    model = PrunableNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 1  # fast run

    for epoch in range(epochs):
        model.train()
        running_loss = 0

        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)

            cls_loss = criterion(outputs, labels)
            sp_loss = sparsity_loss(model)

            loss = cls_loss + lambda_sparse * sp_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {running_loss/len(trainloader):.4f}")

    acc = evaluate(model, testloader, device)
    sparsity = calculate_sparsity(model)

    plot_gates(model)

    return acc, sparsity


if __name__ == "__main__":

    lambdas = [1e-2]   # single run

    results = []

    for l in lambdas:
        print(f"\nTraining with lambda = {l}")
        acc, sparsity = train_model(l)

        results.append((l, acc, sparsity))

    print("\nFinal Results:")
    for r in results:
        print(f"Lambda: {r[0]}, Accuracy: {r[1]:.2f}%, Sparsity: {r[2]:.2f}%")