import torch

def sparsity_loss(model):
    loss = 0
    for gates in model.get_all_gates():
        loss += torch.sum(gates)
    return loss


def calculate_sparsity(model, threshold=0.5):
    total = 0
    pruned = 0

    for gates in model.get_all_gates():
        total += gates.numel()
        pruned += (gates < threshold).sum().item()

    return 100 * pruned / total


def evaluate(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return 100 * correct / total