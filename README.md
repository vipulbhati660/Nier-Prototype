# NIER: Practical Neural-enhanced Low-bitrate Video Conferencing
## Prototype Implementation

This is a working prototype of the NIER system from:
> Zhang et al., "NIER: Practical Neural-enhanced Low-bitrate Video Conferencing", ACM SIGCOMM 2025

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│  SENDER                                                          │
│                                                                  │
│  [Webcam] → [KeypointExtractor] → [DeltaEncoder] → [RateCtrl]  │
│                    ↓ (every N sec)                               │
│             [RefreshEncoder] → [JPEG compress ref frame]        │
│                                          ↓                      │
│                                   [UDP Socket]                  │
└─────────────────────────────────────────────────────────────────┘
                              ↓ network (10–100 Kbps)
┌─────────────────────────────────────────────────────────────────┐
│  RECEIVER                                                        │
│                                                                  │
│  [UDP Socket] → [PacketParser] → [LossRecovery]                │
│                                        ↓                        │
│                              [KeypointBuffer]                   │
│                                        ↓                        │
│              [ref frame] → [DIA Generator] → [Display]         │
└─────────────────────────────────────────────────────────────────┘
```

## Quick Start

### 1. Install dependencies
```bash
pip install numpy opencv-python pillow scipy torch torchvision
```

### 2. Install FOMM (First Order Motion Model) backbone
```bash
git clone https://github.com/AliaksandrSiarohin/first-order-model
# Download vox-cpk.pth.tar checkpoint from their releases
```

### 3. Run demo (offline simulation, no webcam needed)
```bash
python demo/simulate_pipeline.py --input demo/sample.mp4
```

### 4. Run live sender/receiver (two terminals)
```bash
# Terminal 1 – receiver
python -m nier.receiver --port 5000 --display

# Terminal 2 – sender
python -m nier.sender --target 127.0.0.1:5000 --bitrate 50  # Kbps
```

---

## Key Modules

| Module | Description |
|--------|-------------|
| `codec/keypoint_codec.py` | Keypoint quantization, delta encoding, entropy coding |
| `codec/refresh_codec.py` | Reference frame JPEG encoding with quality adaptation |
| `network/packet.py` | Packet framing, sequence numbers, loss detection |
| `network/rate_controller.py` | NIER adaptive bitrate control logic |
| `sender/sender.py` | Main sender pipeline |
| `receiver/receiver.py` | Main receiver pipeline + DIA inference |
| `models/dia_wrapper.py` | Pluggable DIA model interface (FOMM/TPSM) |
| `demo/simulate_pipeline.py` | Offline simulation with quality metrics |

---

## Bitrate Breakdown (at 30fps)

| Component | Bits/frame | @ 30fps |
|-----------|-----------|---------|
| 20 keypoints × 2 coords × 8-bit quantized | ~320 bits | ~9.6 Kbps |
| Jacobians (optional, 2×2 per KP) | ~640 bits | ~19.2 Kbps |
| Occlusion map (downsized) | ~200 bits | ~6 Kbps |
| **Total keypoints only** | **~1160 bits** | **~35 Kbps** |
| Reference frame (JPEG q=40, 256×256) | ~15,000 bits | sent every 2s → +7.5 Kbps amortized |

---

## NIER-specific Novelties Implemented

1. **Adaptive reference refresh** — triggers based on drift score, not fixed timer
2. **Keypoint interpolation on loss** — cubic spline over last 4 keypoints
3. **Jacobian drop mode** — at <20 Kbps, drop Jacobians to save bandwidth  
4. **Graceful degradation** — freeze-last-frame fallback with quality indicator
5. **Dynamic quantization** — adjusts keypoint precision based on bitrate budget
