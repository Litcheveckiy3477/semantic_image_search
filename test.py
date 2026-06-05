import torch

print(torch.__version__)
print("MPS доступний:", torch.backends.mps.is_available())
print("MPS зібраний:", torch.backends.mps.is_built())

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Використовується:", device)