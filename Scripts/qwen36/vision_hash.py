"""Hashed test values for the Qwen 3.6 vision goldens, identical to
Scripts/inkling2/vision_hash.py. NumPy only, so the float64 check runs
without PyTorch."""
import numpy as np


def fmix32(h: int) -> int:
    """MurmurHash3's finalizer."""
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    h ^= h >> 16
    return h


def fnv1a32(text: str) -> int:
    h = 0x811C9DC5
    for byte in text.encode():
        h = ((h ^ byte) * 0x01000193) & 0xFFFFFFFF
    return h


def round_to_bf16(x: np.ndarray) -> np.ndarray:
    """float32 → nearest BF16 (ties to even), returned as float32."""
    bits = x.astype("<f4").view("<u4").astype(np.uint64)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16 << 16
    return bits.astype("<u4").view("<f4")


def hashed_tensor(name: str, count: int, offset: float, scale: float) -> np.ndarray:
    """count values, BF16-exact, reproducible with integer arithmetic.

    h = fmix32(fnv1a32(name) ^ (i * 0x9E3779B9 mod 2^32)); u = (h >> 8) / 2^23 - 1
    (exact in float32); v = float32(offset + scale * u) with scale a power of
    two, so scale * u is exact and the one addition rounds the same with or
    without FMA; the result is rounded to BF16 (ties to even).
    """
    seed = fnv1a32(name)
    i = np.arange(count, dtype=np.uint64)
    h = (np.uint64(seed) ^ ((i * np.uint64(0x9E3779B9)) & np.uint64(0xFFFFFFFF)))
    h = np.array([fmix32(int(x)) for x in h], dtype=np.uint64)
    u = (h >> np.uint64(8)).astype(np.float32) * np.float32(2.0 ** -23) - np.float32(1.0)
    v = np.float32(offset) + np.float32(scale) * u
    return round_to_bf16(v.astype(np.float32))
