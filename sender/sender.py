"""
NIER Sender
-----------
Captures frames from webcam (or video file), extracts keypoints,
applies rate control decisions, and transmits over UDP.

Usage:
  python -m nier.sender --target 127.0.0.1:5000 --bitrate 50
  python -m nier.sender --input video.mp4 --target 127.0.0.1:5000
"""

from __future__ import annotations

import argparse
import socket
import sys
import time
import threading
from typing import Optional

import numpy as np

# Internal imports (relative)
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from codec.keypoint_codec import KeypointEncoder
from codec.refresh_codec import RefreshEncoder, DriftEstimator
from models.dia_wrapper import DIAModel, DIAModelBase
from network.packet import (
    KeypointPacket, RefreshPacket, AckPacket,
    PacketFlags, now_ms, parse_packet
)
from network.rate_controller import RateController, RateControllerConfig


class NIERSender:
    """
    Full NIER sender pipeline.
    """

    def __init__(
        self,
        target_host: str,
        target_port: int,
        model: DIAModelBase,
        target_bps: int = 50_000,
        fps: int = 30,
    ):
        self.target = (target_host, target_port)
        self.model = model
        self.fps = fps

        cfg = RateControllerConfig(
            target_bps=target_bps,
            fps=fps,
            num_keypoints=model.num_keypoints,
        )
        self.rate_ctrl = RateController(cfg)
        self.kp_encoder = KeypointEncoder(bits=16, num_kp=model.num_keypoints)
        self.ref_encoder = RefreshEncoder(
            resolution=model.input_size,
            jpeg_quality=40,
        )
        self.drift_estimator = DriftEstimator()

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)

        self._kp_source: Optional[np.ndarray] = None
        self._jac_source: Optional[np.ndarray] = None
        self._ref_frame: Optional[np.ndarray] = None

        self._running = False
        self._stats = SenderStats()

        # Background thread for receiving ACKs/feedback
        self._ack_thread = threading.Thread(target=self._recv_feedback, daemon=True)

    def run(self, source) -> None:
        """
        Main loop. source is a cv2.VideoCapture or iterable of frames.
        """
        import cv2

        self._running = True
        self._ack_thread.start()

        frame_interval = 1.0 / self.fps
        print(f"[SENDER] Starting → {self.target[0]}:{self.target[1]} "
              f"@ {self.rate_ctrl.cfg.target_bps // 1000} Kbps, {self.fps}fps")

        try:
            while self._running:
                t0 = time.monotonic()

                # Grab frame
                if hasattr(source, "read"):
                    ret, frame_bgr = source.read()
                    if not ret:
                        print("[SENDER] End of source.")
                        break
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                else:
                    try:
                        frame_rgb = next(source)
                    except StopIteration:
                        break

                self._process_frame(frame_rgb)

                # Throttle to target FPS
                elapsed = time.monotonic() - t0
                sleep = frame_interval - elapsed
                if sleep > 0:
                    time.sleep(sleep)

        except KeyboardInterrupt:
            pass
        finally:
            self._running = False
            self._sock.close()
            self._stats.print_summary()

    def _process_frame(self, frame_rgb: np.ndarray) -> None:
        decision = self.rate_ctrl.next_frame_decision()
        if frame_rgb.shape[2] == 3:
        # Ensure it's RGB (not BGR)
            if frame_rgb[0,0,0] > frame_rgb[0,0,2]:  # Heuristic: red channel should be prominent
                frame_rgb = frame_rgb[:, :, ::-1]

        # First frame or refresh triggered
        if self._kp_source is None or decision.trigger_refresh:
            self._send_reference_frame(frame_rgb, decision.seq, decision.jpeg_quality)
            self._kp_source, self._jac_source, _ = self.model.extract_keypoints(frame_rgb)
            self._ref_frame = frame_rgb
            self.drift_estimator.set_reference(self._kp_source)
            self.kp_encoder.reset()
            self.rate_ctrl.mark_refresh_sent()
            self._stats.refreshes += 1
            return

        # Extract keypoints for this frame
        kp_driving, jac_driving, occ_driving = self.model.extract_keypoints(frame_rgb)

        # Estimate drift for next frame's decision
        drift = self.drift_estimator.update(kp_driving)
        self.rate_ctrl.update_feedback(drift=drift, loss_rate=self._stats.estimated_loss_rate)

        # Encode keypoints
        payload = self.kp_encoder.encode(
            kp_driving,
            jacobian=jac_driving,
            occlusion=occ_driving,
            include_jacobians=decision.include_jacobians,
            include_occlusion=decision.include_occlusion,
        )

        flags = 0
        if decision.include_jacobians:
            flags |= PacketFlags.HAS_JACOBIANS
        if decision.include_occlusion:
            flags |= PacketFlags.HAS_OCCLUSION

        pkt = KeypointPacket(
            seq=decision.seq,
            timestamp_ms=now_ms(),
            flags=flags,
            payload=payload,
        )
        raw = pkt.serialize()
        self._send_raw(raw)
        self.rate_ctrl.record_sent(len(raw))
        self._stats.kp_packets += 1
        self._stats.total_bytes += len(raw)

    def _send_reference_frame(self, frame_rgb: np.ndarray, seq: int, jpeg_quality: int) -> None:
        chunks = self.ref_encoder.encode(frame_rgb, jpeg_quality=jpeg_quality)
        total = len(chunks)
        for i, chunk in enumerate(chunks):
            pkt = RefreshPacket(
                seq=seq,
                timestamp_ms=now_ms(),
                flags=PacketFlags.IS_REFRESH,
                chunk_idx=i,
                total_chunks=total,
                jpeg_data=chunk,
            )
            raw = pkt.serialize()
            self._send_raw(raw)
            self.rate_ctrl.record_sent(len(raw))
            self._stats.total_bytes += len(raw)
        self._stats.refresh_bytes += sum(len(c) for c in chunks)
        print(f"[SENDER] Sent reference frame: {sum(len(c) for c in chunks)} bytes in {total} chunks")

    def _send_raw(self, data: bytes) -> None:
        try:
            self._sock.sendto(data, self.target)
        except BlockingIOError:
            pass  # Drop if socket buffer full

    def _recv_feedback(self) -> None:
        """Background thread receiving ACK packets from receiver."""
        fb_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        fb_sock.bind(("", 0))  # Bind to any free port
        fb_sock.settimeout(0.1)
        
        # Send feedback port to receiver via first keypoint packet
        # (Add feedback_port to packet header or send separately)
        
        while self._running:
            try:
                data, addr = fb_sock.recvfrom(64)
                pkt = parse_packet(data)
                if isinstance(pkt, AckPacket):
                    self._stats.last_ack_seq = pkt.seq
                    if pkt.flags & PacketFlags.REQUEST_REFRESH:
                        self.rate_ctrl._current_drift = 0.5  # Force refresh soon
            except (socket.timeout, OSError):
                pass
        fb_sock.close()


class SenderStats:
    def __init__(self):
        self.kp_packets = 0
        self.refreshes = 0
        self.total_bytes = 0
        self.refresh_bytes = 0
        self.estimated_loss_rate = 0.0
        self._start = time.monotonic()

    def print_summary(self):
        elapsed = time.monotonic() - self._start
        avg_kbps = self.total_bytes * 8 / max(elapsed, 1) / 1000
        print(f"\n[SENDER STATS]")
        print(f"  Duration:       {elapsed:.1f}s")
        print(f"  KP packets:     {self.kp_packets}")
        print(f"  Refreshes:      {self.refreshes}")
        print(f"  Total bytes:    {self.total_bytes:,}")
        print(f"  Avg bitrate:    {avg_kbps:.1f} Kbps")
        print(f"  Refresh bytes:  {self.refresh_bytes:,} ({100*self.refresh_bytes/max(self.total_bytes,1):.0f}%)")


def main():
    import cv2

    parser = argparse.ArgumentParser(description="NIER Sender")
    parser.add_argument("--target", default="127.0.0.1:5000", help="host:port of receiver")
    parser.add_argument("--input", default=None, help="Video file (default: webcam 0)")
    parser.add_argument("--bitrate", type=int, default=50, help="Target bitrate in Kbps")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--model", default="stub", choices=["stub", "fomm","tpsm"],
                        help="DIA model: stub (no GPU) or fomm (needs checkpoint)")
    parser.add_argument("--checkpoint", default=None, help="Path to FOMM checkpoint")
    args = parser.parse_args()

    host, port = args.target.rsplit(":", 1)
    port = int(port)

    if args.model == "stub":
        model = DIAModel.create_stub()
        print("[SENDER] Using stub DIA model (numpy only)")
    elif args.model == "tpsm":
        assert args.checkpoint, "--checkpoint required for TPSM model"
        model = DIAModel.create_tpsm(args.checkpoint)
        print("[SENDER] Using TPSM DIA model (higher quality, needs GPU)")
    else:
        assert args.checkpoint, "--checkpoint required for fomm model"
        model = DIAModel.create_fomm(args.checkpoint)

    source = cv2.VideoCapture(args.input if args.input else 0)
    if not source.isOpened():
        print(f"[ERROR] Cannot open source: {args.input or 'webcam'}")
        sys.exit(1)

    sender = NIERSender(
        target_host=host,
        target_port=port,
        model=model,
        target_bps=args.bitrate * 1000,
        fps=args.fps,
    )
    sender.run(source)
    source.release()


if __name__ == "__main__":
    main()
