import torch
import torch.nn as nn


class STEUniformQuantizer(nn.Module):
    """
    Straight-through uniform quantizer for token payloads.

    Input shape:
        [..., dim]
    """

    def __init__(self, num_bits=8, symmetric=True, eps=1e-6):
        super().__init__()
        self.num_bits = num_bits
        self.symmetric = symmetric
        self.eps = eps

    def forward(self, x, enabled=True):
        if (not enabled) or self.num_bits is None or self.num_bits >= 16:
            return x

        if self.symmetric:
            qmax = (1 << (self.num_bits - 1)) - 1
            scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(self.eps) / qmax
            x_int = torch.clamp(torch.round(x / scale), -qmax, qmax)
            x_dequant = x_int * scale
        else:
            qmax = (1 << self.num_bits) - 1
            x_detached = x.detach()
            x_min = x_detached.amin(dim=-1, keepdim=True)
            x_max = x_detached.amax(dim=-1, keepdim=True)
            scale = (x_max - x_min).clamp_min(self.eps) / qmax
            x_int = torch.clamp(torch.round((x - x_min) / scale), 0, qmax)
            x_dequant = x_int * scale + x_min

        return x + (x_dequant - x).detach()


class SelectedTokenQuantizer(nn.Module):
    """
    Quantize selected sparse tokens directly without an encoder-decoder codec.
    """

    def __init__(self, quant_bits=8, symmetric_quant=True, eps=1e-6):
        super().__init__()
        self.quantizer = STEUniformQuantizer(
            num_bits=quant_bits,
            symmetric=symmetric_quant,
            eps=eps,
        )

    def forward(self, tokens, enabled=True):
        # print('quantizerquantizer')
        return self.quantizer(tokens, enabled=enabled)
