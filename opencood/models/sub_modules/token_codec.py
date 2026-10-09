import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class STEUniformQuantizer(nn.Module):
    """
    Straight-through uniform quantizer for latent token payloads.

    Input shape:
        [..., latent_dim]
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


class TokenCodec(nn.Module):
    """
    Token-level communication codec for sparse CAV payloads.

    Typical use in your pipeline:
        selected_tokens (B, K, 256)
            -> encode -> latent (B, K, latent_dim)
            -> optional quantization
            -> decode -> reconstructed_tokens (B, K, 256)

    The design keeps the module independent from spatial indexing so it can be
    inserted between top-k token gathering and scatter-back reconstruction.
    """

    def __init__(
        self,
        in_dim=256,
        latent_dim=64,
        hidden_dim=128,
        quant_bits=8,
        use_quantization=True,
        symmetric_quant=True,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.quant_bits = quant_bits
        self.use_quantization = use_quantization

        self.encoder_norm = nn.LayerNorm(in_dim)
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

        self.decoder_norm = nn.LayerNorm(latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, in_dim),
        )

        self.quantizer = STEUniformQuantizer(
            num_bits=quant_bits,
            symmetric=symmetric_quant,
        )

    def _flatten_tokens(self, tokens):
        original_shape = tokens.shape
        if tokens.dim() == 2:
            flat_tokens = tokens
        elif tokens.dim() == 3:
            flat_tokens = tokens.reshape(-1, original_shape[-1])
        else:
            raise ValueError(
                f"TokenCodec expects [N, C] or [B, K, C] tokens, got shape {original_shape}"
            )
        return flat_tokens, original_shape

    @staticmethod
    def _restore_tokens(flat_tokens, original_shape):
        if len(original_shape) == 2:
            return flat_tokens
        return flat_tokens.view(*original_shape[:-1], flat_tokens.shape[-1])

    def encode(self, tokens):
        flat_tokens, original_shape = self._flatten_tokens(tokens)
        latent = self.encoder(self.encoder_norm(flat_tokens))
        return self._restore_tokens(latent, original_shape)

    def quantize(self, latent, enabled=None):
        if enabled is None:
            enabled = self.use_quantization

        flat_latent, original_shape = self._flatten_tokens(latent)
        quantized = self.quantizer(flat_latent, enabled=enabled)
        return self._restore_tokens(quantized, original_shape)

    def decode(self, latent):
        flat_latent, original_shape = self._flatten_tokens(latent)
        decoded = self.decoder(self.decoder_norm(flat_latent))
        return self._restore_tokens(decoded, original_shape)

    def forward(self, tokens, apply_quantization=None):
        latent = self.encode(tokens)
        quantized_latent = self.quantize(latent, enabled=apply_quantization)
        decoded_tokens = self.decode(quantized_latent)

        aux = {
            "latent_tokens": latent,
            "quantized_latent_tokens": quantized_latent,
            "decoded_tokens": decoded_tokens,
            "quant_bits": self.quant_bits if (apply_quantization is not False and self.use_quantization) else 32,
        }
        return decoded_tokens, aux

    @staticmethod
    def reconstruction_loss(decoded_tokens, target_tokens, loss_type="smooth_l1"):
        if loss_type == "l1":
            return F.l1_loss(decoded_tokens, target_tokens)
        if loss_type == "mse":
            return F.mse_loss(decoded_tokens, target_tokens)
        if loss_type == "smooth_l1":
            return F.smooth_l1_loss(decoded_tokens, target_tokens)
        raise ValueError(f"Unsupported loss_type: {loss_type}")

    @staticmethod
    def estimate_payload_bytes(num_tokens, latent_dim, num_bits=8):
        return float(num_tokens) * float(latent_dim) * float(num_bits) / 8.0

    @staticmethod
    def estimate_payload_log2(num_tokens, latent_dim, num_bits=8):
        payload_bytes = TokenCodec.estimate_payload_bytes(
            num_tokens=num_tokens,
            latent_dim=latent_dim,
            num_bits=num_bits,
        )
        return math.log2(max(payload_bytes, 1.0))
