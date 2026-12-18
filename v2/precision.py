"""Weight-only symmetric codes. Low-bit experiments reconstruct FP32 before inference."""

from copy import deepcopy
import numpy as np
import torch

MODES = ("FP32", "FP16", "INT8", "INT4")


def encode(w, bits):
    if bits not in (4, 8):
        raise ValueError("unsupported bit width")
    qmax = 2 ** (bits - 1) - 1
    dims = tuple(range(1, w.ndim))
    scales = w.abs().amax(dim=dims, keepdim=True) / qmax
    scales = torch.where(scales == 0, torch.ones_like(scales), scales)
    codes = (w / scales).round().clamp(-qmax, qmax).to(torch.int8)
    return codes, scales


def pack(codes, bits):
    """Offset signed values for storage. Pad odd lengths with one zero nibble."""
    raw = (codes.to(torch.int16) + 2 ** (bits - 1)).to(torch.uint8).flatten()
    if bits == 8:
        return raw
    if raw.numel() % 2:
        raw = torch.cat([raw, raw.new_zeros(1)])
    return raw[::2] | (raw[1::2] << 4)


def unpack(raw, bits, shape):
    values = raw if bits == 8 else torch.stack([raw & 15, raw >> 4], dim=1).flatten()
    return (values[: int(np.prod(shape))].float() - 2 ** (bits - 1)).reshape(shape)


@torch.no_grad()
def convert(nets, mode):
    if mode not in MODES:
        raise ValueError(mode)
    copies = deepcopy(nets)
    size = squared = power = count = 0
    for net in copies:
        for param in net.parameters():
            w = param.detach().clone()
            if mode.startswith("INT") and w.ndim > 1:
                bits = int(mode[-1])
                q, scales = encode(w, bits)
                raw = pack(q, bits)
                approx = unpack(raw, bits, w.shape) * scales
                size += raw.numel() + 4 * scales.numel()
            else:
                approx = w.half().float() if mode == "FP16" else w
                size += w.numel() * (2 if mode == "FP16" else 4)
            squared += (w - approx).double().square().sum().item()
            power += w.double().square().sum().item()
            count += w.numel()
            param.copy_(approx)
        if mode == "FP16":
            net.half()
    return copies, dict(
        payload_bytes=size,
        rmse=np.sqrt(squared / count),
        relative_l2=np.sqrt(squared / power),
    )


@torch.inference_mode()
def scores(nets, g, l):
    return torch.stack([net(g, l).sigmoid().float() for net in nets])
