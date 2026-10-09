import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from opencood.models.sub_modules.token_quantizer import STEUniformQuantizer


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
        latent_dim=128,
        hidden_dim=256,
        quant_bits=8,
        use_quantization=True,
        symmetric_quant=True,
        residual_mode=True,
        residual_scale_init=0.1,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.quant_bits = quant_bits
        self.use_quantization = use_quantization
        self.residual_mode = residual_mode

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
        self.output_scale = nn.Parameter(torch.tensor(float(residual_scale_init)))

        final_linear = self.decoder[-1]
        nn.init.normal_(final_linear.weight, mean=0.0, std=1e-3)
        nn.init.constant_(final_linear.bias, 0.0)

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

    def decode(self, latent, base_tokens=None):
        flat_latent, original_shape = self._flatten_tokens(latent)
        decoded = self.decoder(self.decoder_norm(flat_latent))
        if self.residual_mode and base_tokens is not None:
            flat_base_tokens, _ = self._flatten_tokens(base_tokens)
            scale = torch.clamp(self.output_scale, min=0.0, max=1.0)
            decoded = flat_base_tokens + scale * decoded
        return self._restore_tokens(decoded, original_shape)

    def forward(self, tokens, apply_quantization=None):
        print('tokentokentoken')
        latent = self.encode(tokens)
        quantized_latent = self.quantize(latent, enabled=apply_quantization)
        decoded_tokens = self.decode(quantized_latent, base_tokens=tokens)

        aux = {
            "latent_tokens": latent,
            "quantized_latent_tokens": quantized_latent,
            "decoded_tokens": decoded_tokens,
            "quant_bits": self.quant_bits if (apply_quantization is not False and self.use_quantization) else 32,
            "residual_scale": torch.clamp(self.output_scale, min=0.0, max=1.0).detach(),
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
