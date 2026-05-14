"""
NIER Receiver
--------------
Receives UDP packets from the sender, reassembles reference frames,
interpolates lost keypoints, and runs DIA inference to reconstruct video.

Usage:
  python -m nier.receiver --port 5000 --display
  python -m nier.receiver --port 5000 --output out.mp4
"""

from __future__ import annotations

import argparse
import socket
import sys
import time
import threading
from collections import deque
from typing import Optional

import numpy as np

import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from codec.keypoint_codec import KeypointDecoder, interpolate_keypoints
from codec.refresh_codec import RefreshDecoder
from models.dia_wrapper import DIAModel, DIAModelBase
from network.packet import (
    KeypointPacket, RefreshPacket, AckPacket,
    PacketFlags, LossDetector, RefreshReassembler, parse_packet, now_ms
)


class NIERReceiver:
    """
    Full NIER receiver pipeline.
    """

    def __init__(
        self,
        port: int,
        model: DIAModelBase,
        display: bool = False,
        output_path: Optional[str] = None,
        fps: int = 30,
        output_codec: str = "auto",   # "auto", "avc1", "mp4v", "XVID", "MJPG"
    ):
        self.port = port
        self.model = model
        self.display = display
        self.output_path = output_path
        self.fps = fps

        self.kp_decoder = KeypointDecoder()
        self.ref_decoder = RefreshDecoder()
        self.loss_detector = LossDetector()
        self.reassembler = RefreshReassembler()

        self._ref_frame: Optional[np.ndarray] = None
        self._kp_source: Optional[np.ndarray] = None
        self._jac_source: Optional[np.ndarray] = None

        self._kp_history: deque[np.ndarray] = deque(maxlen=8)
        self._last_rendered: Optional[np.ndarray] = None
        self._consecutive_losses = 0
        self._freeze_count = 0

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind(("", port))
        self._sock.settimeout(0.05)

        self._running = False
        self._stats = ReceiverStats()

        self._output_codec = output_codec
        self._render_lock = threading.Lock()
        self._pending_frame: Optional[np.ndarray] = None

    def _send_ack(self, seq: int, request_refresh: bool = False) -> None:
        flags = PacketFlags.REQUEST_REFRESH if request_refresh else 0
        ack = AckPacket(seq=seq, timestamp_ms=now_ms(), flags=flags)
        try:
        # Send to sender's feedback port (sender port + 1 as defined in sender.py)
            self._sock.sendto(ack.serialize(), (self.target_host, self.target_port + 1))
        except Exception:
            pass

    def run(self) -> None:
        import cv2

        self._running = True
        print(f"[RECEIVER] Listening on port {self.port}")

        import platform
        _on_windows = platform.system() == "Windows"
        if _on_windows:
            print("[RECEIVER] Windows detected — using RGB2BGR conversion for display/output")

        writer = None
        if self.output_path:
            h, w = self.model.input_size
            # mp4v on Windows via DirectShow can silently swap R/B channels.
            # Use --codec MJPG as a reliable fallback on Windows if colors are wrong.
            # avc1 = H.264 (best quality, correct colors on all platforms)
            # MJPG = Motion JPEG (larger files but no color issues anywhere)
            writer = None
            codec_order = (
                [self._output_codec] if self._output_codec != "auto"
                else ["avc1", "mp4v", "XVID"]
            )
            for fourcc_str in codec_order:
                fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
                _w = cv2.VideoWriter(
                    self.output_path, fourcc, self.fps, (w, h), isColor=True
                )
                if _w.isOpened():
                    writer = _w
                    print(f"[RECEIVER] VideoWriter opened with codec: {fourcc_str}")
                    break
            if writer is None:
                print("[RECEIVER] WARNING: could not open VideoWriter")

        try:
            while self._running:
                try:
                    data, addr = self._sock.recvfrom(65535)
                    pkt = parse_packet(data)

                    if isinstance(pkt, RefreshPacket):
                        self._handle_refresh(pkt)
                    elif isinstance(pkt, KeypointPacket):
                        self._handle_keypoints(pkt)

                    self._stats.packets_received += 1

                except socket.timeout:
                    # No packet in window — check for excessive loss
                    if self._kp_history and self._freeze_count > 5:
                        pass  # Stay frozen — real system would display quality indicator

                except KeyboardInterrupt:
                    break

                # Render if we have a pending frame
                frame = self._pending_frame
                if frame is not None:
                    self._pending_frame = None

                    if self.display:
                        cv2.imshow("NIER Receiver", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                        overlay = self._add_overlay(frame)
                        cv2.imshow("NIER Receiver", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break

                    if writer:
                        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

        finally:
            self._running = False
            self._sock.close()
            if writer:
                writer.release()
            if self.display:
                cv2.destroyAllWindows()
            self._stats.print_summary()

    def _handle_refresh(self, pkt: RefreshPacket) -> None:
        """Process an incoming refresh chunk."""
        jpeg = self.reassembler.add_chunk(pkt)
        if jpeg is not None:
            # Complete reference frame assembled
            self._ref_frame = self.ref_decoder.decode(jpeg)
            # Re-extract keypoints from new reference
            self._kp_source, self._jac_source, _ = self.model.extract_keypoints(self._ref_frame)
            self.kp_decoder.reset()
            self._kp_history.clear()
            self._consecutive_losses = 0
            self._freeze_count = 0
            print(f"[RECEIVER] New reference frame received ({len(jpeg)} bytes JPEG)")
            self._stats.refreshes += 1
            # Show reference frame immediately
            self._pending_frame = self._ref_frame.copy()

    def _handle_keypoints(self, pkt: KeypointPacket) -> None:
        """Process an incoming keypoint packet — the main per-frame path."""
        if self._ref_frame is None or self._kp_source is None:
            # Haven't received a reference frame yet
            return

        # Loss detection
        lost_seqs = self.loss_detector.record(pkt.seq)
        if lost_seqs:
            self._stats.lost_packets += len(lost_seqs)
            self._consecutive_losses += len(lost_seqs)
            self._handle_loss(len(lost_seqs))
        else:
            self._consecutive_losses = 0

        # Decode keypoints
        try:
            kp_driving, jac_driving, occlusion = self.kp_decoder.decode(pkt.payload)
        except Exception as e:
            print(f"[RECEIVER] Keypoint decode error: {e}")
            return

        self._kp_history.append(kp_driving)
        self._freeze_count = 0

        # Run DIA animation
        rendered = self.model.animate(
            source_frame=self._ref_frame,
            kp_source=self._kp_source,
            kp_driving=kp_driving,
            jacobian_source=self._jac_source,
            jacobian_driving=jac_driving,
            occlusion=occlusion,
        )

        self._last_rendered = rendered
        self._pending_frame = rendered
        self._stats.frames_rendered += 1
        self._send_ack(pkt.seq, request_refresh=(self.loss_detector.loss_rate > 0.1))

    def _handle_loss(self, n_lost: int) -> None:
        """
        NIER loss recovery: interpolate missing keypoints.
        If we have history, synthesize n_lost intermediate frames.
        """
        if len(self._kp_history) < 2 or self._ref_frame is None:
            # Can't interpolate — freeze last frame
            if self._last_rendered is not None:
                self._pending_frame = self._last_rendered.copy()
                self._freeze_count += n_lost
            return

        for step in range(1, n_lost + 1):
            kp_interp = interpolate_keypoints(list(self._kp_history), steps=step)
            rendered = self.model.animate(
                source_frame=self._ref_frame,
                kp_source=self._kp_source,
                kp_driving=kp_interp,
                jacobian_source=self._jac_source,
            )
            self._kp_history.append(kp_interp)
            self._last_rendered = rendered
            self._pending_frame = rendered
            self._stats.interpolated_frames += 1

    def _add_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Add a debug overlay with bitrate/loss/state info."""
        import cv2
        overlay = frame.copy()
        stats = [
            f"Rcvd: {self._stats.packets_received} pkts",
            f"Loss: {self.loss_detector.loss_rate * 100:.1f}%",
            f"Interp: {self._stats.interpolated_frames}",
            f"Refs: {self._stats.refreshes}",
        ]
        y = 20
        for s in stats:
            cv2.putText(overlay, s, (8, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 255, 100), 1, cv2.LINE_AA)
            y += 18
        return overlay


class ReceiverStats:
    def __init__(self):
        self.packets_received = 0
        self.lost_packets = 0
        self.frames_rendered = 0
        self.interpolated_frames = 0
        self.refreshes = 0
        self._start = time.monotonic()

    def print_summary(self):
        elapsed = time.monotonic() - self._start
        total = self.packets_received + self.lost_packets
        loss_pct = 100 * self.lost_packets / max(total, 1)
        print(f"\n[RECEIVER STATS]")
        print(f"  Duration:           {elapsed:.1f}s")
        print(f"  Packets received:   {self.packets_received}")
        print(f"  Packets lost:       {self.lost_packets} ({loss_pct:.1f}%)")
        print(f"  Frames rendered:    {self.frames_rendered}")
        print(f"  Interpolated:       {self.interpolated_frames}")
        print(f"  Reference refreshes:{self.refreshes}")


def main():
    parser = argparse.ArgumentParser(description="NIER Receiver")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--display", action="store_true", help="Show live video window")
    parser.add_argument("--output", default=None, help="Save output to video file")
    parser.add_argument("--model", default="stub", choices=["stub", "fomm","tpsm"], help="DIA model to use")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--config", default=None, help="Path to config file")
    parser.add_argument(
        "--codec", default="auto",
        help='VideoWriter codec: auto (tries avc1/mp4v/XVID), MJPG, avc1, mp4v, XVID. '
             'Use MJPG on Windows if colors are wrong in the output MP4.'
    )
    args = parser.parse_args()

    if args.model == "stub":
        model = DIAModel.create_stub()
        print("[RECEIVER] Using stub DIA model")
    elif args.model == "tpsm":
        assert args.checkpoint
        model = DIAModel.create_tpsm(args.checkpoint)
        print("[RECEIVER] Using TPSM DIA model")
    else:
        assert args.checkpoint
        model = DIAModel.create_fomm(args.checkpoint)

    recv = NIERReceiver(
        port=args.port,
        model=model,
        display=args.display,
        output_path=args.output,
        output_codec=args.codec,
    )
    recv.run()


if __name__ == "__main__":
    main()
