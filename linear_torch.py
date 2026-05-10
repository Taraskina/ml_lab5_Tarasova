import torch
import torch.nn as nn
import torch.nn.functional as F


class TorchMLP(torch.nn.Module):
    """
    MLP, реализованный с использованием стандартных слоев PyTorch
    """
    def __init__(
            self, 
            input_dim: int,
            hidden_dim: int,
            output_dim: int,
    ):
        super().__init__()
        
        #используем стандартные слои PyTorch
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.activation = nn.ReLU()
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(x)
        x = self.activation(x)
        x = self.layer2(x)
        return x


class ClassificationLoss(torch.nn.Module):
    """
    Функция потерь для классификации (кросс-энтропия)
    """
    def __init__(self):
        super().__init__()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Вычисляет кросс-энтропийную потерю
        
        Args:
            logits: тензор логитов размера (batch_size, num_classes)
            targets: тензор меток размера (batch_size,)
            
        Returns:
            Скалярный тензор с потерей
        """
        #используем готовую функцию
        return F.cross_entropy(logits, targets)
