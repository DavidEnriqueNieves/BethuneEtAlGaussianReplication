"""
Function used to define the interpolant networks used in the paper
"""
from torch import Tensor
import torch
from torch.nn import Conv2d


# | Layer ID | # Layers | Layer Type                                                                 |
# |----------|----------|-----------------------------------------------------------------------------|
# | a        | 1        | Linear (2 → 32), activation: **SiLU**                                       |
# | b        | 4        | Linear (32 → 32), activation: **SiLU**                                      |
# | c        | 1        | Linear (32 → 32), no activation                                             |
# | d        | 1        | **Three output heads**: <br> - Linear (32 → 1) → f₁ <br> - Linear (32 → 1) → f₂ <br> - Linear (32 → 1) → f₃ |
# | e        | Output   | Final computation: **f₁(x) · f₂(x) + f₃(x²)**                              |

class BethuneGaussianEbm(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(BethuneGaussianEbm, self).__init__()
        self._layer_a = torch.nn.Linear(input_dim, hidden_dim)
        self._layer_b = torch.nn.ModuleList([torch.nn.Linear(hidden_dim, hidden_dim) for _ in range(4)])
        self._layer_c = torch.nn.Linear(hidden_dim, hidden_dim)
        self._layer_d1 = torch.nn.Linear(hidden_dim, 1)
        self._layer_d2 = torch.nn.Linear(hidden_dim, 1)
        self._layer_d3 = torch.nn.Linear(hidden_dim, 1)
        self._activation_layera = torch.nn.SiLU()
        self._activation_layerb = torch.nn.SiLU()
        

    def forward(self, x: torch.Tensor ) -> torch.Tensor:

        x: torch.Tensor = self._activation_layera(self._layer_a(x))
        for layer in self._layer_b:
            x = self._activation_layerb(layer(x))
        
        x = self._layer_c(x)
        f1 = self._layer_d1(x)
        f2 = self._layer_d2(x)
        f3 = self._layer_d3(x**2)
        return f1 * f2 + f3


