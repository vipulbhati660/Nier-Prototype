"""
NIER Offline Simulation
-------------------------
Simulates the full NIER pipeline on a video file (or synthetic frames),
measuring quality and bitrate without needing two machines or a webcam.

Simulates:
  - Packet loss (configurable %)
  - Network jitter
  - Bitrate constraints

Reports:
  - Average PSNR / SSIM (if scikit-image available)
  - Actual bitrate used
  - Fraction of frames interpolated vs rendered vs frozen
  - Per-refresh drift scores

Usage:
  python demo/simulate_pipeline.py                          # synthetic video
  python demo/simulate_pipeline.py --input video.mp4
  python demo/simulate_pipeline.py --loss 0.05 --bitrate 30
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import random
import struct
from collections import defaultdict
from typing import Optional
from unittest import result

import numpy as np
from PIL import Image

# Allow importing from parent directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from codec.keypoint_codec import KeypointEncoder, KeypointDecoder, interpolate_keypoints
from codec.refresh_codec import RefreshEncoder, RefreshDecoder, DriftEstimator
from models.dia_wrapper import DIAModel
from network.packet import (
    KeypointPacket, RefreshPacket, RefreshReassembler,
    LossDetector, PacketFlags, now_ms
)
from network.rate_controller import RateController, RateControllerConfig


def generate_synthetic_video(n_frames: int = 120, size: int = 256) -> list[np.ndarray]:
    """
    Generate a synthetic 'talking head' video: a colored circle that
    moves smoothly (simulating head motion) with color cycling.
    """
    frames = []
    for i in range(n_frames):
        img = np.ones((size, size, 3), dtype=np.uint8) * 30

        # Slowly moving background blob
        t = i / n_frames * 2 * np.pi
        cx = int(size // 2 + np.cos(t * 0.7) * size * 0.15)
        cy = int(size // 2 + np.sin(t * 0.5) * size * 0.12)

        # Draw "head" ellipse
        Y, X = np.ogrid[:size, :size]
        head_mask = ((X - cx)**2 / (size * 0.25)**2 + (Y - cy)**2 / (size * 0.30)**2) <= 1
        r = int(180 + 40 * np.sin(t))
        g = int(140 + 30 * np.cos(t * 1.3))
        b = int(160 + 20 * np.sin(t * 0.8))
        img[head_mask] = [r, g, b]

        # "Eyes"
        for ex_off in [-0.12, 0.12]:
            ex = int(cx + ex_off * size)
            ey = int(cy - 0.07 * size)
            eye_mask = ((X - ex)**2 + (Y - ey)**2) <= (size * 0.04)**2
            img[eye_mask] = [30, 30, 50]

        # "Mouth" — moves to simulate speech
        mouth_open = abs(np.sin(t * 4)) * 0.05 * size
        mx = cx
        my = int(cy + 0.12 * size)
        mouth_mask = ((X - mx)**2 / (size * 0.08)**2 +
                      (Y - my)**2 / (max(mouth_open, 2))**2) <= 1
        img[mouth_mask] = [200, 80, 80]

        frames.append(img)
    return frames


def simulate_network(
    data: bytes,
    loss_rate: float = 0.02,
    corrupt_rate: float = 0.0,
) -> Optional[bytes]:
    """
    Simulate UDP packet loss and corruption.
    Returns None if the packet is dropped.
    """
    if random.random() < loss_rate:
        return None
    if corrupt_rate > 0 and random.random() < corrupt_rate:
        # Flip some random bytes
        arr = bytearray(data)
        for _ in range(random.randint(1, 3)):
            idx = random.randint(0, len(arr) - 1)
            arr[idx] ^= 0xFF
        return bytes(arr)
    return data


class SimulationResult:
    def __init__(self):
        self.frame_records = []   # list of dicts per frame
        self.total_bytes_kp = 0
        self.total_bytes_refresh = 0
        self.n_refreshes = 0
        self.n_interpolated = 0
        self.n_frozen = 0
        self.n_rendered = 0
        self.drift_scores = []
        self.start_time = time.monotonic()

    def elapsed(self):
        return time.monotonic() - self.start_time

    def avg_bitrate_kbps(self, fps: int) -> float:
        total_bits = (self.total_bytes_kp + self.total_bytes_refresh) * 8
        duration_s = len(self.frame_records) / fps
        return total_bits / duration_s / 1000 if duration_s > 0 else 0

    def print_summary(self, fps: int = 30):
        total = len(self.frame_records)
        print("\n" + "=" * 55)
        print("  NIER SIMULATION RESULTS")
        print("=" * 55)
        print(f"  Total frames:         {total}")
        print(f"  Rendered (DIA):       {self.n_rendered}  ({100*self.n_rendered/max(total,1):.0f}%)")
        print(f"  Interpolated (loss):  {self.n_interpolated}  ({100*self.n_interpolated/max(total,1):.0f}%)")
        print(f"  Frozen (fallback):    {self.n_frozen}  ({100*self.n_frozen/max(total,1):.0f}%)")
        print(f"  Reference refreshes:  {self.n_refreshes}")
        print(f"  KP bytes:             {self.total_bytes_kp:,}")
        print(f"  Refresh bytes:        {self.total_bytes_refresh:,}")
        print(f"  Avg bitrate:          {self.avg_bitrate_kbps(fps):.1f} Kbps")
        if self.drift_scores:
            print(f"  Avg drift score:      {np.mean(self.drift_scores):.3f}")
            print(f"  Max drift score:      {max(self.drift_scores):.3f}")
        print("=" * 55)

        # Try PSNR
        psnrs = [r["psnr"] for r in self.frame_records if r.get("psnr") is not None]
        if psnrs:
            print(f"  Avg PSNR:             {np.mean(psnrs):.2f} dB")
            print(f"  Min PSNR:             {min(psnrs):.2f} dB")
        print("=" * 55)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(float) - b.astype(float))**2)
    if mse == 0:
        return 100.0
    return 20 * np.log10(255.0 / np.sqrt(mse))


def run_simulation(
    frames: list[np.ndarray],
    loss_rate: float = 0.02,
    target_kbps: int = 50,
    fps: int = 30,
    save_frames: bool = False,
    output_dir: Optional[str] = None,
    model: Optional[str] = None,
    checkpoint_path: Optional[str] = None,
) -> SimulationResult:

    result = SimulationResult()
    if model==None:
        model = DIAModel.create_stub(num_keypoints=20, size=256)
    else:
        model=DIAModel.create_fomm(checkpoint_path)

    # Sender-side components
    cfg = RateControllerConfig(
        target_bps=target_kbps * 1000,
        fps=fps,
        num_keypoints=model.num_keypoints,
    )
    rate_ctrl = RateController(cfg)
    kp_enc = KeypointEncoder(bits=16, num_kp=model.num_keypoints)
    ref_enc = RefreshEncoder(resolution=model.input_size, jpeg_quality=40)
    drift_est = DriftEstimator()

    # Receiver-side components
    kp_dec = KeypointDecoder()
    ref_dec = RefreshDecoder()
    reassembler = RefreshReassembler()
    loss_det = LossDetector()

    # Receiver state
    ref_frame_rx: Optional[np.ndarray] = None
    kp_source_rx: Optional[np.ndarray] = None
    jac_source_rx: Optional[np.ndarray] = None
    kp_history_rx: list[np.ndarray] = []
    last_rendered_rx: Optional[np.ndarray] = None

    if save_frames and output_dir:
        os.makedirs(output_dir, exist_ok=True)

    print(f"[SIM] {len(frames)} frames | loss={loss_rate*100:.0f}% | target={target_kbps} Kbps")
    print(f"[SIM] Model: {model}")
    print()

    kp_source_tx: Optional[np.ndarray] = None
    jac_source_tx: Optional[np.ndarray] = None

    for i, frame in enumerate(frames):
        decision = rate_ctrl.next_frame_decision()
        frame_rec = {"idx": i, "psnr": None, "type": "unknown"}

        # ── SENDER SIDE ──────────────────────────────────────────────────────

        if kp_source_tx is None or decision.trigger_refresh:
            # Send reference frame
            chunks = ref_enc.encode(frame, jpeg_quality=decision.jpeg_quality)
            total_ref_bytes = sum(len(c) for c in chunks)

            for ci, chunk in enumerate(chunks):
                pkt = RefreshPacket(
                    seq=decision.seq,
                    timestamp_ms=now_ms(),
                    flags=PacketFlags.IS_REFRESH,
                    chunk_idx=ci,
                    total_chunks=len(chunks),
                    jpeg_data=chunk,
                )
                raw = pkt.serialize()
                # Simulate network (loss less likely for refresh due to FEC in real system)
                received = simulate_network(raw, loss_rate=loss_rate * 0.3)
                if received:
                    rx_pkt = RefreshPacket.deserialize(received)
                    jpeg = reassembler.add_chunk(rx_pkt)
                    if jpeg is not None:
                        ref_frame_rx = ref_dec.decode(jpeg)
                        kp_source_rx, jac_source_rx, _ = model.extract_keypoints(ref_frame_rx)
                        kp_dec.reset()
                        kp_history_rx = []
                        result.n_refreshes += 1

            result.total_bytes_refresh += total_ref_bytes
            kp_source_tx, jac_source_tx, _ = model.extract_keypoints(frame)
            drift_est.set_reference(kp_source_tx)
            kp_enc.reset()
            rate_ctrl.mark_refresh_sent()
            frame_rec["type"] = "refresh"
            result.frame_records.append(frame_rec)
            continue

        # Normal keypoint frame
        kp_driving, jac_driving, occ_driving = model.extract_keypoints(frame)
        drift = drift_est.update(kp_driving)
        result.drift_scores.append(drift)
        rate_ctrl.update_feedback(drift=drift, loss_rate=loss_det.loss_rate)

        payload = kp_enc.encode(
            kp_driving,
            jacobian=jac_driving,
            include_jacobians=decision.include_jacobians,
            include_occlusion=False,
        )

        flags = PacketFlags.HAS_JACOBIANS if decision.include_jacobians else 0
        pkt = KeypointPacket(seq=decision.seq, timestamp_ms=now_ms(),
                             flags=flags, payload=payload)
        raw = pkt.serialize()
        result.total_bytes_kp += len(raw)
        rate_ctrl.record_sent(len(raw))

        # ── NETWORK SIMULATION ───────────────────────────────────────────────
        received = simulate_network(raw, loss_rate=loss_rate)

        # ── RECEIVER SIDE ────────────────────────────────────────────────────
        rendered_frame: Optional[np.ndarray] = None

        if received is None:
            # Packet lost — interpolate
            lost_seqs = loss_det.record(decision.seq + 999)  # trigger gap detection
            if len(kp_history_rx) >= 2 and ref_frame_rx is not None:
                kp_interp = interpolate_keypoints(kp_history_rx, steps=1)
                rendered_frame = model.animate(
                    source_frame=ref_frame_rx,
                    kp_source=kp_source_rx,
                    kp_driving=kp_interp,
                    jacobian_source=jac_source_rx,
                )
                if len(kp_history_rx) == 0 or not np.array_equal(kp_history_rx[-1], kp_interp):
                    kp_history_rx.append(kp_interp)
                result.n_interpolated += 1
                frame_rec["type"] = "interpolated"
                # kp_history_rx.append(kp_interp)
                # result.n_interpolated += 1
                # frame_rec["type"] = "interpolated"
            elif last_rendered_rx is not None:
                rendered_frame = last_rendered_rx.copy()
                result.n_frozen += 1
                frame_rec["type"] = "frozen"
        else:
            loss_det.record(decision.seq)
            try:
                rx_pkt = KeypointPacket.deserialize(received)
                if ref_frame_rx is not None and kp_source_rx is not None:
                    kp_d, jac_d, _ = kp_dec.decode(rx_pkt.payload)
                    kp_history_rx.append(kp_d)
                    if len(kp_history_rx) > 8:
                        kp_history_rx = kp_history_rx[-8:]

                    rendered_frame = model.animate(
                        source_frame=ref_frame_rx,
                        kp_source=kp_source_rx,
                        kp_driving=kp_d,
                        jacobian_source=jac_source_rx,
                        jacobian_driving=jac_d,
                    )
                    result.n_rendered += 1
                    frame_rec["type"] = "rendered"
            except Exception as e:
                if last_rendered_rx is not None:
                    rendered_frame = last_rendered_rx.copy()
                result.n_frozen += 1
                frame_rec["type"] = "frozen"

        if rendered_frame is not None:
            last_rendered_rx = rendered_frame
            # Compute PSNR against original frame
            orig_resized = np.array(
                Image.fromarray(frame).resize(model.input_size, Image.BILINEAR)
            )
            frame_rec["psnr"] = psnr(orig_resized, rendered_frame)

            if save_frames and output_dir:
                # rendered_frame is always RGB (our internal convention)
                img = Image.fromarray(rendered_frame.astype(np.uint8), mode="RGB")
                img.save(os.path.join(output_dir, f"frame_{i:04d}.png"))

        result.frame_records.append(frame_rec)

        if (i + 1) % 30 == 0:
            bps_so_far = (result.total_bytes_kp + result.total_bytes_refresh) * 8
            duration = (i + 1) / fps
            print(f"  [{i+1:4d}/{len(frames)}]  "
                  f"bw={bps_so_far/duration/1000:.1f}Kbps  "
                  f"loss={loss_det.loss_rate*100:.1f}%  "
                  f"drift={drift:.3f}  "
                  f"state={rate_ctrl.current_state.name}")

    return result


def main():
    parser = argparse.ArgumentParser(description="NIER Offline Simulation")
    parser.add_argument("--input", default=None, help="Input video file (default: synthetic)")
    parser.add_argument("--loss", type=float, default=0.02, help="Packet loss rate (0-1)")
    parser.add_argument("--bitrate", type=int, default=50, help="Target bitrate in Kbps")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--frames", type=int, default=120, help="Frames to simulate (synthetic)")
    parser.add_argument("--save-frames", action="store_true", help="Save rendered frames")
    parser.add_argument("--output-dir", default="sim_output", help="Dir for saved frames")
    parser.add_argument("--model", choices=["stub", "fomm"], default="fomm", help="DIA model to use")
    parser.add_argument("--checkpoint-path", default=None, help="Path to FOMM checkpoint (required if --model=fomm)")
    args = parser.parse_args()

    if args.input:
        import cv2
        cap = cv2.VideoCapture(args.input)
        frames = []
        while True:
            ret, f = cap.read()
            if not ret:
                break
            frames.append(f[:, :, ::-1].copy())   # BGR→RGB; all frames are RGB from here on
        cap.release()
        print(f"[SIM] Loaded {len(frames)} frames from {args.input}")
    else:
        print(f"[SIM] Generating {args.frames} synthetic frames...")
        frames = generate_synthetic_video(n_frames=args.frames)

    result = run_simulation(
        frames=frames,
        loss_rate=args.loss,
        target_kbps=args.bitrate,
        fps=args.fps,
        save_frames=args.save_frames,
        output_dir=args.output_dir,
        model=args.model,
        checkpoint_path=args.checkpoint_path,
    )
    result.print_summary(fps=args.fps)


if __name__ == "__main__":
    main()