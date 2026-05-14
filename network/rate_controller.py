"""
NIER Adaptive Rate Controller
-------------------------------
This is the core networking contribution of NIER: deciding at each frame
whether to send keypoints only, keypoints + Jacobians, or trigger a
reference frame refresh — all subject to a bitrate budget.

State machine:
  STREAMING   — normal operation, sending keypoints each frame
  DEGRADED    — high loss or drift; drop Jacobians to save bandwidth
  REFRESHING  — sending a new reference frame (costs ~15x a KP packet)

Bitrate estimation uses an EWMA over observed send times.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional


class SenderState(Enum):
    STREAMING  = auto()
    DEGRADED   = auto()
    REFRESHING = auto()


@dataclass
class RateControllerConfig:
    # Target bitrate in bits per second
    target_bps: int = 50_000          # 50 Kbps default

    # Keypoint encoding sizes (bits) — after quantization
    bits_per_keypoint_full: int = 32   # x,y (16b each)
    bits_per_jacobian:      int = 64   # 2×2 matrix, 16b each entry
    bits_per_occlusion:     int = 200  # run-length encoded occlusion map

    # Overhead: headers + UDP/IP
    bits_overhead_per_packet: int = 200

    # Number of keypoints the DIA model uses
    num_keypoints: int = 20

    # Reference refresh policy
    refresh_jpeg_quality:   int   = 40      # JPEG quality for ref frame
    refresh_interval_max_s: float = 5.0     # Force refresh every N seconds
    drift_threshold:        float = 0.5    # Trigger refresh if drift > this
    loss_rate_threshold:    float = 0.05    # Switch to DEGRADED above this

    # EWMA smoothing for bandwidth estimate
    bw_ewma_alpha: float = 0.1

    fps: int = 30


class RateController:
    """
    Decides per-frame what to encode and whether to trigger a refresh.
    Closely follows the NIER paper's adaptive control described in §4.
    """

    def __init__(self, config: Optional[RateControllerConfig] = None):
        self.cfg = config or RateControllerConfig()
        self.state = SenderState.STREAMING

        self._last_refresh_time: float = -999.0   # force first-frame refresh
        self._seq: int = 0

        # Estimated available bandwidth (bits/s), initialized to target
        self._bw_estimate: float = float(self.cfg.target_bps)

        # Recent send sizes for bandwidth estimation
        self._send_log: deque[tuple[float, int]] = deque(maxlen=100)

        # Drift score from receiver (0 = perfect, 1 = very bad)
        self._current_drift: float = 0.0
        self._current_loss_rate: float = 0.0

        # Per-frame budget in bits
        self._frame_budget_bits: float = self.cfg.target_bps / self.cfg.fps

    def update_feedback(self, drift: float, loss_rate: float) -> None:
        """
        Update from receiver feedback (ACK packets carry these estimates).
        """
        self._current_drift = drift
        self._current_loss_rate = loss_rate
        self._update_state()

    def _update_state(self) -> None:
        loss = self._current_loss_rate
        drift = self._current_drift

        if loss > self.cfg.loss_rate_threshold * 3 or drift > self.cfg.drift_threshold * 2:
            self.state = SenderState.DEGRADED
        elif self.state == SenderState.DEGRADED and loss < self.cfg.loss_rate_threshold * 0.8:
            self.state = SenderState.STREAMING

    def next_frame_decision(self) -> "FrameDecision":
        """
        Returns what the sender should do for the next frame.
        Call once per frame before encoding.
        """
        now = time.monotonic()

        # Decide if we need a reference refresh
        time_since_refresh = now - self._last_refresh_time
        if time_since_refresh < 2.0:  # Minimum 2 seconds between refreshes
            needs_refresh = False
        else:
            force_refresh = time_since_refresh >= self.cfg.refresh_interval_max_s
            drift_refresh = self._current_drift > self.cfg.drift_threshold

            needs_refresh = force_refresh or drift_refresh

        # Decide what KP data to include based on budget and state
        budget = self._frame_budget_bits

        kp_bits = self.cfg.num_keypoints * self.cfg.bits_per_keypoint_full
        jac_bits = self.cfg.num_keypoints * self.cfg.bits_per_jacobian
        occ_bits = self.cfg.bits_per_occlusion
        overhead = self.cfg.bits_overhead_per_packet

        include_jacobians = (
            self.state != SenderState.DEGRADED
            and (kp_bits + jac_bits + overhead) <= budget
        )
        include_occlusion = (
            self.state == SenderState.STREAMING
            and (kp_bits + jac_bits + occ_bits + overhead) <= budget
        )

        # Dynamic quantization bits based on budget headroom
        headroom = budget - kp_bits - overhead
        if headroom < 0:
            # Very tight budget: reduce KP precision
            quant_bits = 8
        elif headroom > kp_bits:
            # Plenty of headroom: full 16-bit precision
            quant_bits = 16
        else:
            quant_bits = 12

        return FrameDecision(
            seq=self._seq,
            send_keypoints=True,
            include_jacobians=include_jacobians,
            include_occlusion=include_occlusion,
            trigger_refresh=needs_refresh,
            quant_bits=quant_bits,
            jpeg_quality=self._adaptive_jpeg_quality(),
            state=self.state,
        )

    def mark_refresh_sent(self) -> None:
        self._last_refresh_time = time.monotonic()
        self.state = SenderState.STREAMING

    def _adaptive_jpeg_quality(self) -> int:
        """
        Adjust JPEG quality for reference frames based on available bandwidth.
        Higher quality = larger frame = more bandwidth used during refresh burst.
        """
        bw = self._bw_estimate
        target = self.cfg.target_bps
        ratio = bw / target if target > 0 else 1.0

        if ratio > 1.5:
            return 60
        elif ratio > 1.0:
            return 50
        elif ratio > 0.7:
            return 40
        else:
            return 30   # minimum quality to keep face recognizable

    def record_sent(self, bytes_sent: int) -> None:
        """Log a sent packet for bandwidth estimation."""
        now = time.monotonic()
        self._send_log.append((now, bytes_sent * 8))

        # Estimate BW over last second
        cutoff = now - 1.0
        recent = [(t, b) for t, b in self._send_log if t >= cutoff]
        if len(recent) > 1:
            total_bits = sum(b for _, b in recent)
            elapsed = recent[-1][0] - recent[0][0]
            if elapsed > 0:
                measured = total_bits / elapsed
                α = self.cfg.bw_ewma_alpha
                self._bw_estimate = α * measured + (1 - α) * self._bw_estimate

    @property
    def estimated_bitrate_kbps(self) -> float:
        return self._bw_estimate / 1000

    @property
    def current_state(self) -> SenderState:
        return self.state


@dataclass
class FrameDecision:
    seq:               int
    send_keypoints:    bool
    include_jacobians: bool
    include_occlusion: bool
    trigger_refresh:   bool
    quant_bits:        int           # 8, 12, or 16
    jpeg_quality:      int           # for reference frame
    state:             SenderState

    def estimated_bits(self, num_keypoints: int = 20) -> int:
        bits = num_keypoints * 32  # base: x,y @ 16b each
        if self.include_jacobians:
            bits += num_keypoints * 64
        if self.include_occlusion:
            bits += 200
        bits += 200  # overhead
        return bits

    def __str__(self) -> str:
        refresh_tag = " [REFRESH]" if self.trigger_refresh else ""
        jac_tag = "+J" if self.include_jacobians else ""
        occ_tag = "+O" if self.include_occlusion else ""
        return (f"FrameDecision(seq={self.seq}, state={self.state.name}, "
                f"KP{jac_tag}{occ_tag}, q={self.quant_bits}b{refresh_tag})")
