"""
NIER Keypoint Codec
---------------------
Encodes/decodes keypoint arrays from the DIA model into a compact binary
representation suitable for low-bitrate transmission.

Keypoint format from FOMM/TPSM:
  value:    (N, 2) float32  — normalized coordinates in [-1, 1]
  jacobian: (N, 2, 2) float32 — local affine transform at each KP (optional)

Encoding steps:
  1. Quantize float coordinates to integers (8/12/16 bits)
  2. Delta-encode from previous frame's keypoints (reduces magnitude)
  3. Variable-length pack with a simple prefix code
  4. Pack Jacobians separately (can be dropped at low bitrate)

Occlusion map:
  The DIA model also outputs an occlusion/heatmap; we encode a heavily
  downsampled version using run-length encoding.
"""

from __future__ import annotations

import struct
import numpy as np
from typing import Optional, Tuple


# Coordinate range for normalization: DIA models use [-1, 1]
COORD_RANGE = 2.0  # total range

# Maximum delta we encode (if larger, we send absolute, not delta)
MAX_DELTA_ENCODE = 0.3   # in normalized coords


class KeypointQuantizer:
    """
    Quantizes float keypoints to integers and vice versa.
    """

    def __init__(self, bits: int = 16):
        self.bits = bits
        self.levels = 2 ** bits
        self.scale = self.levels / COORD_RANGE      # levels per unit

    def quantize(self, kp: np.ndarray) -> np.ndarray:
        """
        kp: (..., 2) float32 in [-1, 1]
        returns: (..., 2) int32 in [0, levels-1]
        """
        clipped = np.clip(kp, -1.0, 1.0)
        shifted = clipped + 1.0   # map to [0, 2]
        quantized = (shifted * self.scale).astype(np.int32)
        return np.clip(quantized, 0, self.levels - 1)

    def dequantize(self, q: np.ndarray) -> np.ndarray:
        """
        q: (..., 2) int32
        returns: (..., 2) float32 in [-1, 1]
        """
        shifted = q.astype(np.float32) / self.scale
        return (shifted - 1.0).astype(np.float32)

    def quantize_jacobian(self, jac: np.ndarray) -> np.ndarray:
        """
        jac: (..., 2, 2) float32, typically in [-2, 2]
        returns: (..., 2, 2) int16
        """
        # Jacobians tend to cluster near identity; scale differently
        scaled = np.clip(jac * (self.levels / 4.0), -(self.levels // 2), self.levels // 2 - 1)
        return scaled.astype(np.int16)

    def dequantize_jacobian(self, q: np.ndarray) -> np.ndarray:
        return q.astype(np.float32) / (self.levels / 4.0)


class KeypointEncoder:
    """
    Encodes a frame's keypoints into bytes.
    Supports absolute and delta encoding.
    """

    def __init__(self, bits: int = 16, num_kp: int = 20):
        self.quantizer = KeypointQuantizer(bits)
        self.bits = bits
        self.num_kp = num_kp
        self._prev_kp_q: Optional[np.ndarray] = None  # previous quantized KPs

    def encode(
        self,
        kp_value: np.ndarray,                    # (N, 2) float32
        jacobian: Optional[np.ndarray] = None,   # (N, 2, 2) float32
        occlusion: Optional[np.ndarray] = None,  # (H, W) float32
        include_jacobians: bool = True,
        include_occlusion: bool = False,
    ) -> bytes:
        """
        Returns compact bytes encoding of keypoints for one frame.
        
        Wire format:
          [1B flags][1B num_kp][1B quant_bits]
          [N * 2 * (bits//8) bytes] kp data (absolute or delta)
          [optional: N * 4 * 2 bytes] jacobian data
          [optional: variable] occlusion RLE
        """
        kp_q = self.quantizer.quantize(kp_value)   # (N, 2) int32

        # Decide absolute vs delta encoding
        use_delta = False
        if self._prev_kp_q is not None:
            delta = kp_q - self._prev_kp_q
            max_abs_delta = np.abs(delta).max()
            # Delta saves bits if motion is small
            if max_abs_delta < self.quantizer.levels * (MAX_DELTA_ENCODE / COORD_RANGE):
                use_delta = True

        flags = 0
        if use_delta:
            flags |= 0x01
        if include_jacobians and jacobian is not None:
            flags |= 0x02
        if include_occlusion and occlusion is not None:
            flags |= 0x04

        # Header
        header = struct.pack("BBB", flags, self.num_kp, self.bits)

        # Keypoint data
        if use_delta:
            assert self._prev_kp_q is not None
            kp_data_arr = (kp_q - self._prev_kp_q).astype(np.int16)
            kp_bytes = kp_data_arr.tobytes()
        else:
            dtype = np.uint16 if self.bits == 16 else (np.uint8 if self.bits == 8 else np.int16)
            kp_bytes = kp_q.astype(dtype).tobytes()

        self._prev_kp_q = kp_q

        parts = [header, kp_bytes]

        # Jacobian data
        if flags & 0x02:
            jac_q = self.quantizer.quantize_jacobian(jacobian)  # (N, 2, 2) int16
            parts.append(jac_q.tobytes())

        # Occlusion (run-length encoded, heavily quantized)
        if flags & 0x04:
            parts.append(_encode_occlusion(occlusion))

        return b"".join(parts)

    def reset(self) -> None:
        """Call this when a new reference frame is sent."""
        self._prev_kp_q = None


class KeypointDecoder:
    """
    Decodes keypoint bytes back to float arrays.
    """

    def __init__(self):
        self._prev_kp_q: Optional[np.ndarray] = None

    def decode(self, data: bytes) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Returns: (kp_value, jacobian_or_None, occlusion_or_None)
          kp_value: (N, 2) float32
          jacobian: (N, 2, 2) float32 or None
          occlusion: (H, W) float32 or None
        """
        offset = 0
        flags, num_kp, bits = struct.unpack_from("BBB", data, offset)
        offset += 3

        quantizer = KeypointQuantizer(bits)
        kp_bytes_len = num_kp * 2 * (2 if bits == 16 else (1 if bits == 8 else 2))

        is_delta     = bool(flags & 0x01)
        has_jacobian = bool(flags & 0x02)
        has_occlusion = bool(flags & 0x04)

        # Decode keypoints
        kp_raw = np.frombuffer(data[offset:offset + kp_bytes_len], dtype=np.int16 if is_delta else np.uint16)
        kp_raw = kp_raw.reshape(num_kp, 2)
        offset += kp_bytes_len

        if is_delta:
            if self._prev_kp_q is None:
                # Lost reference — treat as absolute (degrade gracefully)
                kp_q = kp_raw.astype(np.int32)
            else:
                kp_q = (self._prev_kp_q + kp_raw.astype(np.int32))
        else:
            kp_q = kp_raw.astype(np.int32)

        self._prev_kp_q = kp_q
        kp_value = quantizer.dequantize(kp_q)

        # Decode Jacobians
        jacobian = None
        if has_jacobian:
            jac_len = num_kp * 4 * 2   # N * 2*2 * sizeof(int16)
            jac_raw = np.frombuffer(data[offset:offset + jac_len], dtype=np.int16)
            jac_raw = jac_raw.reshape(num_kp, 2, 2)
            jacobian = quantizer.dequantize_jacobian(jac_raw)
            offset += jac_len

        # Decode occlusion
        occlusion = None
        if has_occlusion:
            occlusion, consumed = _decode_occlusion(data[offset:])
            offset += consumed

        return kp_value, jacobian, occlusion

    def reset(self) -> None:
        self._prev_kp_q = None


def _encode_occlusion(occlusion: np.ndarray, target_size: int = 16) -> bytes:
    """
    Encode occlusion map as a small binary grid + run-length encoding.
    occlusion: (H, W) float32 in [0, 1]
    """
    # Downsample to target_size × target_size
    from PIL import Image
    img = Image.fromarray((occlusion * 255).astype(np.uint8))
    img = img.resize((target_size, target_size), Image.BILINEAR)
    arr = np.array(img)

    # Binarize at 0.5
    binary = (arr > 127).flatten()

    # Simple run-length encoding
    rle = []
    count = 1
    for i in range(1, len(binary)):
        if binary[i] == binary[i - 1]:
            count += 1
        else:
            rle.append(count)
            count = 1
    rle.append(count)

    # Pack: first bit tells us first value (0 or 1)
    first_val = int(binary[0])
    packed = struct.pack("BB", first_val, len(rle))
    for r in rle:
        packed += struct.pack("B", min(r, 255))

    return packed


def _decode_occlusion(data: bytes, target_size: int = 16) -> Tuple[np.ndarray, int]:
    if len(data) < 2:
        raise ValueError("Insufficient occlusion data")
    
    first_val = data[0]
    n_runs = data[1]
    offset = 2
    
    if offset + n_runs > len(data):
        raise ValueError("Occlusion run data truncated")
    
    current = first_val
    pixels = []
    for i in range(n_runs):
        count = data[offset + i]
        pixels.extend([current] * count)
        current = 1 - current
    
    total = target_size * target_size
    if len(pixels) < total:
        pixels.extend([0] * (total - len(pixels)))
    elif len(pixels) > total:
        pixels = pixels[:total]
    
    arr = np.array(pixels, dtype=np.float32).reshape(target_size, target_size)
    return arr, offset + n_runs
# def _decode_occlusion(data: bytes, target_size: int = 16) -> Tuple[np.ndarray, int]:
#     """
#     Returns (occlusion_map, bytes_consumed).
#     occlusion_map: (target_size, target_size) float32
#     """
#     first_val = data[0]
#     n_runs = data[1]
#     offset = 2

#     current = first_val
#     pixels = []
#     for i in range(n_runs):
#         count = data[offset + i]
#         pixels.extend([current] * count)
#         current = 1 - current

#     # Pad or trim to target_size^2
#     total = target_size * target_size
#     pixels = (pixels + [0] * total)[:total]

#     arr = np.array(pixels, dtype=np.float32).reshape(target_size, target_size)
#     return arr, offset + n_runs


def interpolate_keypoints(
    kp_history: list[np.ndarray],
    steps: int = 1
) -> np.ndarray:
    """
    NIER loss recovery: interpolate missing keypoints using
    cubic spline over the last few received keypoints.
    
    kp_history: list of (N, 2) arrays, most recent last
    steps: how many frames were lost
    Returns: (N, 2) interpolated keypoints for the next frame
    """
    if len(kp_history) == 0:
        raise ValueError("Need at least one history frame")
    if len(kp_history) == 1:
        return kp_history[-1].copy()

    # Simple linear extrapolation (works well for small gaps)
    if len(kp_history) < 3 or steps == 1:
        v = kp_history[-1] - kp_history[-2]
        return np.clip(kp_history[-1] + v * steps, -1.0, 1.0)

    # Cubic extrapolation using last 4 points
    from scipy.interpolate import CubicSpline
    n_hist = min(len(kp_history), 4)
    recent = kp_history[-n_hist:]
    t = np.arange(n_hist)
    t_pred = n_hist - 1 + steps

    N, D = recent[0].shape
    result = np.zeros((N, D), dtype=np.float32)

    for n in range(N):
        for d in range(D):
            vals = np.array([f[n, d] for f in recent])
            cs = CubicSpline(t, vals, extrapolate=True)
            result[n, d] = float(np.clip(cs(t_pred), -1.0, 1.0))

    return result
