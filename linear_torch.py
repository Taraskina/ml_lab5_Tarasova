import torch 


class TorchMLP(torch.nn.Module):
    """
    Реализуйте многослойный перцептрон (MLP) с использованием класса линейного слоя из pytorch.
    По сути, вы выполняете то же самое, что и в CustomMLP из linear_custom.py, только тут -- с использованием 
    встроенного линейного слоя torch.nn.Linear.

    Попробуйте использовать также батч нормализацию (torch.nn.BatchNorm1d) и Dropout (torch.nn.Dropout)
    """

    def __init__(
            self, 
            input_dim: int,
            hidden_dim: int,
            output_dim: int,
    ):
        super().__init__()

    
    def forward(self, x:torch.Tensor) -> torch.Tensor:
        pass 


class ClassificationLoss(torch.nn.Module):
    """
    Реализуйте класс функции потерь для задачи классификации 
    без использования встроенных функций потерь из pytorch.

    Можете реализовать, например, кросс-энтропию
    """

    def __init__(self):
        super().__init__()

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        pass