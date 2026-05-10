import torch
import torch.nn as nn


class LinearLayerFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor = None  # bias может быть опциональным
    ):
        """
        forward --- это метод, который выполняет прямое распространение 
        (вычисление выхода слоя на основе входных данных и параметров).

        Входные параметры метода forward:
        - input: тензор входных данных (batch_size, in_features)
        - weight: тензор весов (out_features, in_features)
        - bias: тензор смещений (out_features,)
        Выходные параметры метода forward:
        - output: тензор выходных данных (batch_size, out_features)
        """
        # Сохраняем тензоры для использования в backward
        ctx.save_for_backward(input, weight, bias)
        
        # Вычисляем выход: input @ weight^T + bias
        output = input @ weight.t()
        if bias is not None:
            output += bias.unsqueeze(0).expand_as(output)
            
        return output

    @staticmethod
    def backward(
        ctx,
        grad_output: torch.Tensor
    ):
        """
        backward --- это метод, который выполняет обратное распространение 
        (вычисление градиентов по входу и параметрам на основе градиентов по выходу).

        Входные параметры метода backward:
        - grad_output: тензор градиентов по выходу (batch_size, out_features)
        Выходные параметры метода backward:
        - grad_input: тензор градиентов по входу (batch_size, in_features)
        - grad_weight: тензор градиентов по весам (out_features, in_features)
        - grad_bias: тензор градиентов по смещениям (out_features,)   
        """
        # Получаем сохраненные тензоры
        input, weight, bias = ctx.saved_tensors
        
        # Вычисляем градиенты
        grad_input = grad_output @ weight
        grad_weight = grad_output.t() @ input
        
        # Градиент для bias
        if bias is not None:
            grad_bias = grad_output.sum(dim=0)
        else:
            grad_bias = None
            
        return grad_input, grad_weight, grad_bias


class LinearLayerModule(torch.nn.Module):
    def __init__(
            self,
            in_features: int,
            out_features: int,
            bias: bool = True
    ):
        """
        Инициализация весов и гиперпараметров слоя
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Инициализируем веса
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter('bias', None)
            
        self.__init_weights()

    def __init_weights(self):
        """
        Инициализация весов по Каймингу
        """
        # Инициализация весов
        nn.init.kaiming_uniform_(self.weight, nonlinearity='relu')
        
        # Инициализация bias
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / (fan_in ** 0.5)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        Используйте LinearLayerFunction для выполнения прямого прохода линейного слоя.
        """
        # Вызываем нашу кастомную функцию
        return LinearLayerFunction.apply(input, self.weight, self.bias)


class CustomMLP(torch.nn.Module):
    def __init__(
            self, 
            input_dim: int,
            hidden_dim: int,
            output_dim: int,
    ):
        super().__init__()
        
        # Создаем два линейных слоя с активацией ReLU между ними
        self.layer1 = LinearLayerModule(input_dim, hidden_dim)
        self.activation = nn.ReLU()
        self.layer2 = LinearLayerModule(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        forward метод для всей сети целиком
        """
        x = self.layer1(x)
        x = self.activation(x)
        x = self.layer2(x)
        return x