"""
NIER Reference Frame Codec
-----------------------------
Handles encoding/decoding/chunking of reference frames.

Reference frames are sent as JPEG at reduced resolution to limit bandwidth
impact. They are chunked to stay under UDP MTU limits.

NIER novelty: adaptive refresh triggering based on drift score, not a
fixed timer — this avoids unnecessary refresh bursts when the face is
relatively static.
"""

from __future__ import annotations

import io
from math import dist
import numpy as np
from typing import Optional
from PIL import Image


# Maximum UDP payload (leaving room for IP/UDP headers)
UDP_MTU = 1400  # bytes
REFRESH_CHUNK_SIZE = UDP_MTU - 16   # subtract REFRESH header


class RefreshEncoder:
    """
    Encodes a reference frame into chunked JPEG bytes.
    """

    def __init__(
        self,
        resolution: tuple[int, int] = (256, 256),
        jpeg_quality: int = 40,
    ):
        self.resolution = resolution
        self.jpeg_quality = jpeg_quality

    def encode(
        self,
        frame: np.ndarray,              # (H, W, 3) uint8 BGR or RGB
        jpeg_quality: Optional[int] = None,
    ) -> list[bytes]:
        """
        Encode a reference frame and return a list of chunks.
        Each chunk fits in one UDP packet.
        
        Returns list of raw JPEG chunk bytes (not yet packet-wrapped).
        Caller pairs with RefreshPacket wrappers.
        """
        q = jpeg_quality or self.jpeg_quality
        
        # Convert BGR→RGB if needed (OpenCV uses BGR)
        if frame.shape[2] == 3:
            rgb = frame[:, :, ::-1]  # BGR to RGB
        else:
            rgb = frame

        # Resize to target resolution
        img = Image.fromarray(rgb.astype(np.uint8))
        img = img.resize(self.resolution, Image.LANCZOS)

        # JPEG encode
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=q, optimize=True)
        jpeg_bytes = buf.getvalue()

        # Chunk
        chunks = []
        offset = 0
        while offset < len(jpeg_bytes):
            chunk = jpeg_bytes[offset:offset + REFRESH_CHUNK_SIZE]
            chunks.append(chunk)
            offset += REFRESH_CHUNK_SIZE

        return chunks

    def estimate_bytes(self, frame: np.ndarray, quality: Optional[int] = None) -> int:
        """Estimate encoded size without actually encoding (cheap approximation)."""
        q = quality or self.jpeg_quality
        # Very rough: JPEG of a 256x256 face at quality 40 ≈ 8-15 KB
        base = 256 * 256 * 3
        compression_ratio = max(5, 100 // q * 3)
        return base // compression_ratio


class RefreshDecoder:
    """
    Decodes a JPEG reference frame from bytes.
    """

    def decode(self, jpeg_bytes: bytes) -> np.ndarray:
        """
        Returns (H, W, 3) uint8 RGB array.
        """
        buf = io.BytesIO(jpeg_bytes)
        img = Image.open(buf).convert("RGB")
        return np.array(img, dtype=np.uint8)


class DriftEstimator:
    """
    Estimates the visual drift between the reference frame and the
    current reconstructed frame.

    NIER uses drift to decide when a reference refresh is needed —
    this avoids the quality degradation that accumulates over time
    as the DIA model's errors compound.

    Drift is estimated without a full reconstruction pass by comparing
    the distribution of keypoint magnitudes over time.
    """

    def __init__(self, window: int = 30, alpha: float = 0.1):
        self.window = window
        self.alpha = alpha
        self._drift_ewma: float = 0.0
        self._ref_kp: Optional[np.ndarray] = None
        self._kp_history: list[np.ndarray] = []

    def set_reference(self, kp: np.ndarray) -> None:
        """Called when a new reference frame is set."""
        self._ref_kp = kp.copy()
        self._kp_history = []
        self._drift_ewma = 0.0

    def update(self, kp: np.ndarray) -> float:
        """
        Update with a new keypoint observation.
        Returns current drift estimate in [0, 1].
        """
        self._kp_history.append(kp)
        if len(self._kp_history) > self.window:
            self._kp_history.pop(0)

        if self._ref_kp is None:
            return 0.0
        
        vel = 0.0
        if len(self._kp_history) >= 2:
            vel = float(np.sqrt(
            ((self._kp_history[-1] - self._kp_history[-2]) ** 2).sum(axis=-1).mean()
        ))
    
        diff = kp - self._ref_kp
        dist = float(np.sqrt((diff ** 2).sum(axis=-1).mean()))
        normalized = min(dist / 0.3, 1.0)
    
        raw_drift = 0.7 * normalized + 0.3 * min(vel / 0.1, 1.0)
        self._drift_ewma = self.alpha * raw_drift + (1 - self.alpha) * self._drift_ewma
        return self._drift_ewma


        # # Drift = normalized distance from reference keypoints
        # diff = kp - self._ref_kp
        # dist = float(np.sqrt((diff ** 2).sum(axis=-1).mean()))
        # # Normalize: 0.3 in coord space = severe drift
        # normalized = min(dist / 0.3, 1.0)

        # Velocity: large rapid changes indicate scene change → need refresh
        if len(self._kp_history) >= 2:
            vel = float(np.sqrt(
                ((self._kp_history[-1] - self._kp_history[-2]) ** 2).sum(axis=-1).mean()
            ))
        else:
            vel = 0.0

        raw_drift = 0.7 * normalized + 0.3 * min(vel / 0.1, 1.0)
        self._drift_ewma = self.alpha * raw_drift + (1 - self.alpha) * self._drift_ewma

        return self._drift_ewma

    @property
    def current_drift(self) -> float:
        return self._drift_ewma
