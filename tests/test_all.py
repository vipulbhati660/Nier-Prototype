"""
NIER Test Suite
----------------
Tests all components with numpy only (no GPU, no webcam).
Run: python -m pytest tests/ -v
  or: python tests/test_all.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import struct
import numpy as np


# ─── Packet tests ─────────────────────────────────────────────────────────────

def test_keypoint_packet_roundtrip():
    from network.packet import KeypointPacket
    payload = b"\x01\x02\x03\x04" * 10
    pkt = KeypointPacket(seq=42, timestamp_ms=12345, flags=0x03, payload=payload)
    raw = pkt.serialize()
    decoded = KeypointPacket.deserialize(raw)
    assert decoded.seq == 42
    assert decoded.timestamp_ms == 12345
    assert decoded.flags == 0x03
    assert decoded.payload == payload
    print("  ✓ KeypointPacket roundtrip")


def test_refresh_packet_roundtrip():
    from network.packet import RefreshPacket
    jpeg_chunk = b"\xff\xd8" + b"\xaa" * 100 + b"\xff\xd9"
    pkt = RefreshPacket(seq=7, timestamp_ms=999, flags=0x04,
                        chunk_idx=0, total_chunks=3, jpeg_data=jpeg_chunk)
    raw = pkt.serialize()
    decoded = RefreshPacket.deserialize(raw)
    assert decoded.seq == 7
    assert decoded.chunk_idx == 0
    assert decoded.total_chunks == 3
    assert decoded.jpeg_data == jpeg_chunk
    print("  ✓ RefreshPacket roundtrip")


def test_loss_detector():
    from network.packet import LossDetector
    det = LossDetector()
    assert det.record(1) == []
    assert det.record(2) == []
    lost = det.record(5)      # seqs 3,4 are lost
    assert 3 in lost and 4 in lost
    assert det.total_lost == 2
    assert det.total_received == 3
    print("  ✓ LossDetector gap detection")


def test_refresh_reassembler():
    from network.packet import RefreshPacket, RefreshReassembler
    data = b"A" * 3000   # 3 KB of "JPEG"
    chunk_size = 1200
    chunks = [data[i:i+chunk_size] for i in range(0, len(data), chunk_size)]
    total = len(chunks)

    reassembler = RefreshReassembler()
    result = None
    for i, chunk in enumerate(chunks):
        pkt = RefreshPacket(seq=1, timestamp_ms=0, flags=0,
                            chunk_idx=i, total_chunks=total, jpeg_data=chunk)
        r = reassembler.add_chunk(pkt)
        if i < total - 1:
            assert r is None
        else:
            result = r
    assert result == data
    print("  ✓ RefreshReassembler chunking/reassembly")


# ─── Codec tests ──────────────────────────────────────────────────────────────

def test_keypoint_quantizer():
    from codec.keypoint_codec import KeypointQuantizer
    q = KeypointQuantizer(bits=16)
    original = np.random.uniform(-1, 1, (20, 2)).astype(np.float32)
    quantized = q.quantize(original)
    recovered = q.dequantize(quantized)
    max_err = np.abs(original - recovered).max()
    assert max_err < 0.001, f"Quantization error too large: {max_err}"
    print(f"  ✓ Keypoint quantizer (max err={max_err:.6f})")


def test_keypoint_codec_absolute():
    from codec.keypoint_codec import KeypointEncoder, KeypointDecoder
    enc = KeypointEncoder(bits=16, num_kp=20)
    dec = KeypointDecoder()

    kp = np.random.uniform(-0.8, 0.8, (20, 2)).astype(np.float32)
    jac = np.tile(np.eye(2), (20, 1, 1)).astype(np.float32) + \
          np.random.normal(0, 0.05, (20, 2, 2)).astype(np.float32)

    payload = enc.encode(kp, jacobian=jac, include_jacobians=True)
    kp_out, jac_out, _ = dec.decode(payload)

    err = np.abs(kp - kp_out).max()
    assert err < 0.001, f"KP error: {err}"
    print(f"  ✓ Keypoint absolute encode/decode (max err={err:.6f})")


def test_keypoint_codec_delta():
    from codec.keypoint_codec import KeypointEncoder, KeypointDecoder
    enc = KeypointEncoder(bits=16, num_kp=20)
    dec = KeypointDecoder()

    kp0 = np.random.uniform(-0.5, 0.5, (20, 2)).astype(np.float32)
    # First frame (absolute)
    p0 = enc.encode(kp0, include_jacobians=False)
    dec.decode(p0)

    # Second frame — small motion → should be delta-encoded
    kp1 = kp0 + np.random.uniform(-0.05, 0.05, (20, 2)).astype(np.float32)
    p1 = enc.encode(kp1, include_jacobians=False)

    kp1_out, _, _ = dec.decode(p1)
    err = np.abs(kp1 - kp1_out).max()
    assert err < 0.001, f"Delta KP error: {err}"

    # Delta packet should be smaller than absolute
    assert len(p1) <= len(p0) + 10  # allow small overhead
    print(f"  ✓ Keypoint delta encode/decode (max err={err:.6f})")


def test_keypoint_interpolation():
    from codec.keypoint_codec import interpolate_keypoints
    # Linear motion → interpolation should be accurate
    kp_hist = [
        np.array([[i * 0.01, i * 0.02]], dtype=np.float32) for i in range(4)
    ]
    interp = interpolate_keypoints(kp_hist, steps=1)
    expected = np.array([[0.03, 0.06]], dtype=np.float32)
    err = np.abs(interp - expected).max()
    assert err < 0.03, f"Interpolation error: {err}"
    print(f"  ✓ Keypoint interpolation (max err={err:.6f})")


def test_refresh_codec():
    from codec.refresh_codec import RefreshEncoder, RefreshDecoder
    enc = RefreshEncoder(resolution=(64, 64), jpeg_quality=50)
    dec = RefreshDecoder()

    frame = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
    chunks = enc.encode(frame, jpeg_quality=50)
    assert len(chunks) >= 1

    jpeg = b"".join(chunks)
    recovered = dec.decode(jpeg)
    assert recovered.shape == (64, 64, 3)
    print(f"  ✓ RefreshEncoder/Decoder ({sum(len(c) for c in chunks)} bytes, {len(chunks)} chunks)")


def test_drift_estimator():
    from codec.refresh_codec import DriftEstimator
    est = DriftEstimator()

    kp_ref = np.zeros((20, 2), dtype=np.float32)
    est.set_reference(kp_ref)

    # Small motion → low drift
    kp_small = kp_ref + 0.01
    d1 = est.update(kp_small)
    assert d1 < 0.2, f"Expected low drift, got {d1}"

    # Large motion → higher drift
    for _ in range(10):
        est.update(kp_ref + 0.5)
    d2 = est.current_drift
    assert d2 > d1, f"Expected higher drift after large motion"
    print(f"  ✓ DriftEstimator (small={d1:.3f}, large={d2:.3f})")


# ─── Rate controller tests ────────────────────────────────────────────────────

def test_rate_controller_decisions():
    from network.rate_controller import RateController, RateControllerConfig, SenderState
    cfg = RateControllerConfig(target_bps=50_000, fps=30, num_keypoints=20)
    rc = RateController(cfg)

    # First frame → should trigger refresh
    d = rc.next_frame_decision()
    assert d.trigger_refresh, "First frame must trigger refresh"

    rc.mark_refresh_sent()

    # Normal frame
    d2 = rc.next_frame_decision()
    assert d2.send_keypoints

    # Simulate high loss → should degrade
    rc.update_feedback(drift=0.0, loss_rate=0.15)
    d3 = rc.next_frame_decision()
    assert rc.current_state == SenderState.DEGRADED
    assert not d3.include_jacobians, "Degraded mode should drop Jacobians"
    print("  ✓ RateController state machine (STREAMING → DEGRADED)")


def test_rate_controller_bitrate_estimation():
    from network.rate_controller import RateController
    rc = RateController()
    for _ in range(30):
        rc.record_sent(bytes_sent=200)
    assert rc.estimated_bitrate_kbps > 0
    print(f"  ✓ RateController bitrate estimation ({rc.estimated_bitrate_kbps:.1f} Kbps)")


# ─── Model stub test ──────────────────────────────────────────────────────────

def test_stub_model_keypoints():
    from models.dia_wrapper import DIAModel
    model = DIAModel.create_stub(num_keypoints=20, size=64)
    frame = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    kp, jac, occ = model.extract_keypoints(frame)
    assert kp.shape == (20, 2)
    assert np.all(kp >= -1) and np.all(kp <= 1)
    assert jac.shape == (20, 2, 2)
    print(f"  ✓ Stub model keypoint extraction (KP in [-1,1])")


def test_stub_model_animate():
    from models.dia_wrapper import DIAModel
    model = DIAModel.create_stub(num_keypoints=20, size=64)
    src = np.random.randint(80, 180, (64, 64, 3), dtype=np.uint8)
    kp_s, jac_s, _ = model.extract_keypoints(src)

    drv = np.random.randint(80, 180, (64, 64, 3), dtype=np.uint8)
    kp_d, jac_d, _ = model.extract_keypoints(drv)

    out = model.animate(src, kp_s, kp_d, jac_s, jac_d)
    assert out.shape == (64, 64, 3)
    assert out.dtype == np.uint8
    print(f"  ✓ Stub model animation (output shape {out.shape})")


# ─── Integration test ─────────────────────────────────────────────────────────

def test_end_to_end_pipeline():
    """Simulate 10 frames through the full encode/network/decode loop."""
    from codec.keypoint_codec import KeypointEncoder, KeypointDecoder
    from models.dia_wrapper import DIAModel
    from network.packet import LossDetector

    model = DIAModel.create_stub(num_keypoints=20, size=64)
    enc = KeypointEncoder(bits=16, num_kp=20)
    dec = KeypointDecoder()
    loss_det = LossDetector()

    # Generate source reference
    src = np.random.randint(50, 200, (64, 64, 3), dtype=np.uint8)
    kp_source, jac_source, _ = model.extract_keypoints(src)

    psnrs = []
    for i in range(10):
        # Simulate driving frame with small motion
        drv = np.clip(src.astype(int) + np.random.randint(-10, 10, src.shape), 0, 255).astype(np.uint8)
        kp_d, jac_d, _ = model.extract_keypoints(drv)

        payload = enc.encode(kp_d, jacobian=jac_d, include_jacobians=True)
        kp_rx, jac_rx, _ = dec.decode(payload)

        out = model.animate(src, kp_source, kp_rx, jac_source, jac_rx)

        drv_resized = np.array(
            __import__("PIL").Image.fromarray(drv).resize((64, 64))
        )
        mse = np.mean((drv_resized.astype(float) - out.astype(float))**2)
        p = 20 * np.log10(255.0 / (mse**0.5 + 1e-8))
        psnrs.append(p)

    avg_psnr = np.mean(psnrs)
    assert avg_psnr > 15, f"PSNR too low: {avg_psnr}"
    print(f"  ✓ End-to-end pipeline (10 frames, avg PSNR={avg_psnr:.1f} dB)")


# ─── Runner ───────────────────────────────────────────────────────────────────

def run_all():
    tests = [
        ("Packets", [
            test_keypoint_packet_roundtrip,
            test_refresh_packet_roundtrip,
            test_loss_detector,
            test_refresh_reassembler,
        ]),
        ("Codec", [
            test_keypoint_quantizer,
            test_keypoint_codec_absolute,
            test_keypoint_codec_delta,
            test_keypoint_interpolation,
            test_refresh_codec,
            test_drift_estimator,
        ]),
        ("Rate Control", [
            test_rate_controller_decisions,
            test_rate_controller_bitrate_estimation,
        ]),
        ("DIA Model", [
            test_stub_model_keypoints,
            test_stub_model_animate,
        ]),
        ("Integration", [
            test_end_to_end_pipeline,
        ]),
    ]

    total = passed = failed = 0
    failures = []

    for group, fns in tests:
        print(f"\n── {group} ──")
        for fn in fns:
            total += 1
            try:
                fn()
                passed += 1
            except Exception as e:
                failed += 1
                failures.append((fn.__name__, str(e)))
                print(f"  ✗ {fn.__name__}: {e}")

    print(f"\n{'='*40}")
    print(f"  {passed}/{total} tests passed", end="")
    if failed:
        print(f"  ({failed} FAILED)")
        for name, err in failures:
            print(f"    FAIL: {name}: {err}")
    else:
        print("  — ALL PASSED ✓")
    print('='*40)
    return failed == 0


if __name__ == "__main__":
    success = run_all()
    sys.exit(0 if success else 1)
