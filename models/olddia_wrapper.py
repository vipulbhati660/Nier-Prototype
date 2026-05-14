"""
NIER DIA Model Wrapper
-----------------------
Pluggable interface for Deep Image Animation (DIA) backbone models.
All models operate on single-channel (H, W) uint8 grayscale frames.

Backends:
  1. STUB  — numpy only, no PyTorch. For testing without GPU.
  2. FOMM  — First Order Motion Model (AliaksandrSiarohin/first-order-model)
  3. TPSM  — Thin-Plate Spline Motion Model (yoyo-nb/Thin-Plate-Spline-Motion-Model)
             CVPR 2022. Better quality than FOMM; same NIER interface.

Quick start:
  model = DIAModel.create_stub()
  model = DIAModel.create_fomm("vox-cpk.pth.tar")
  model = DIAModel.create_tpsm("vox.pth.tar", config="vox-256.yaml")

Shared interface (grayscale in, grayscale out):
  kp, jac, occ = model.extract_keypoints(frame_gray)   # (H,W) uint8 in
  out = model.animate(src_gray, kp_src, kp_drv, ...)   # (H,W) uint8 out
"""

from __future__ import annotations

import os
import sys
from abc import ABC, abstractmethod
from typing import Optional, Tuple

import numpy as np


# ─── Abstract base ────────────────────────────────────────────────────────────

class DIAModelBase(ABC):

    @abstractmethod
    def extract_keypoints(
        self,
        frame: np.ndarray,              # (H, W) uint8 grayscale
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Returns:
          kp_value:  (N, 2) float32  coordinates in [-1, 1]
          jacobian:  (N, 2, 2) float32  or None
          occlusion: (H, W) float32 in [0,1]  or None
        """
        ...

    @abstractmethod
    def animate(
        self,
        source_frame: np.ndarray,           # (H, W) uint8 grayscale
        kp_source: np.ndarray,              # (N, 2) float32
        kp_driving: np.ndarray,             # (N, 2) float32
        jacobian_source: Optional[np.ndarray] = None,
        jacobian_driving: Optional[np.ndarray] = None,
        occlusion: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Returns (H, W) uint8 grayscale reconstructed frame."""
        ...

    @property
    @abstractmethod
    def num_keypoints(self) -> int: ...

    @property
    @abstractmethod
    def input_size(self) -> Tuple[int, int]: ...   # (H, W)


# ─── Shared preprocessing helpers ────────────────────────────────────────────

def _gray_to_3ch_tensor(frame: np.ndarray, size: int, device):
    """
    Convert (H, W) uint8 grayscale to a (1, 3, size, size) float32 tensor.
    FOMM and TPSM both expect 3-channel input even for grayscale content —
    we simply repeat the single channel three times.
    """
    import torch
    from PIL import Image
    img = Image.fromarray(frame.astype(np.uint8))
    # img = img.convert("L")
    img = img.resize((size, size), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0          # (size, size)
    arr3 = np.stack([arr, arr, arr], axis=0)               # (3, size, size)
    return torch.from_numpy(arr3).unsqueeze(0).to(device) 
    # return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device) # (1, 3, size, size)


def _tensor_to_gray(tensor) -> np.ndarray:
    """
    Convert (1, 3, H, W) or (1, 1, H, W) float32 output tensor to (H, W) uint8.
    Average the channels if 3-channel output.
    """
    arr = tensor[0].permute(1, 2, 0).cpu().numpy()    # (H, W, C)
    if arr.shape[2] == 3:
        arr = arr.mean(axis=2)                         # (H, W)
    else:
        arr = arr[:, :, 0]
    return (np.clip(arr, 0, 1) * 255).astype(np.uint8)


# ─── Stub model (numpy only) ─────────────────────────────────────────────────

class StubDIAModel(DIAModelBase):
    """
    Numpy-only stub. No PyTorch, no GPU. For pipeline testing.
    Uses image-gradient saliency for keypoints and bilinear warping for animation.
    """

    def __init__(self, num_kp: int = 20, size: int = 256):
        self._num_kp = num_kp
        self._size = size
        rng = np.random.RandomState(42)
        self._anchors = rng.uniform(-0.8, 0.8, (num_kp, 2)).astype(np.float32)

    @property
    def num_keypoints(self) -> int:
        return self._num_kp

    @property
    def input_size(self) -> Tuple[int, int]:
        return (self._size, self._size)

    def extract_keypoints(self, frame: np.ndarray):
        from PIL import Image
        # Normalise to (size, size) grayscale
        if frame.ndim == 3:
            frame = np.array(Image.fromarray(frame.astype(np.uint8)).convert("L"))
        img = Image.fromarray(frame.astype(np.uint8), mode="L")
        img = img.resize((self._size, self._size), Image.BILINEAR)
        gray = np.array(img, dtype=np.float32) / 255.0

        gy = np.diff(gray, axis=0, prepend=gray[:1])
        gx = np.diff(gray, axis=1, prepend=gray[:, :1])
        saliency = np.sqrt(gx**2 + gy**2)
        saliency /= saliency.max() + 1e-8

        kp_value = np.zeros((self._num_kp, 2), dtype=np.float32)
        r = 16
        for i, anchor in enumerate(self._anchors):
            ax = int((anchor[0] + 1) / 2 * (self._size - 1))
            ay = int((anchor[1] + 1) / 2 * (self._size - 1))
            x0, x1 = max(0, ax - r), min(self._size, ax + r)
            y0, y1 = max(0, ay - r), min(self._size, ay + r)
            patch = saliency[y0:y1, x0:x1]
            if patch.sum() > 1e-6:
                py, px = np.mgrid[y0:y1, x0:x1]
                w = patch / patch.sum()
                cx, cy = (px * w).sum(), (py * w).sum()
            else:
                cx, cy = ax, ay
            kp_value[i, 0] = cx / (self._size / 2) - 1.0
            kp_value[i, 1] = cy / (self._size / 2) - 1.0

        jacobian = np.tile(np.eye(2, dtype=np.float32), (self._num_kp, 1, 1))
        occlusion = np.ones((self._size // 4, self._size // 4), dtype=np.float32)
        return kp_value, jacobian, occlusion

    def animate(self, source_frame, kp_source, kp_driving,
                jacobian_source=None, jacobian_driving=None, occlusion=None):
        from PIL import Image
        if source_frame.ndim == 3:
            source_frame = np.array(Image.fromarray(source_frame.astype(np.uint8)).convert("L"))
        img = Image.fromarray(source_frame.astype(np.uint8), mode="L")
        img = img.resize((self._size, self._size), Image.LANCZOS)
        src = np.array(img, dtype=np.float32) / 255.0  # (H, W)

        displacement = kp_driving - kp_source
        H, W = self._size, self._size
        gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
        gx = gx / (W / 2) - 1.0
        gy = gy / (H / 2) - 1.0

        flow_x = np.zeros((H, W), dtype=np.float32)
        flow_y = np.zeros((H, W), dtype=np.float32)
        weight_sum = np.zeros((H, W), dtype=np.float32)
        sigma = 0.15
        for i in range(self._num_kp):
            kx, ky = kp_source[i]
            dx, dy = displacement[i]
            w = np.exp(-((gx - kx)**2 + (gy - ky)**2) / (2 * sigma**2))
            flow_x += w * dx
            flow_y += w * dy
            weight_sum += w
        weight_sum = np.maximum(weight_sum, 1e-8)
        flow_x /= weight_sum
        flow_y /= weight_sum

        sx = np.clip((gx - flow_x + 1.0) * (W / 2), 0, W - 1.001)
        sy = np.clip((gy - flow_y + 1.0) * (H / 2), 0, H - 1.001)
        x0 = sx.astype(np.int32)
        y0 = sy.astype(np.int32)
        x1 = np.clip(x0 + 1, 0, W - 1)
        y1 = np.clip(y0 + 1, 0, H - 1)
        fx, fy = sx - x0, sy - y0

        result = (src[y0, x0] * (1 - fx) * (1 - fy)
                  + src[y0, x1] * fx * (1 - fy)
                  + src[y1, x0] * (1 - fx) * fy
                  + src[y1, x1] * fx * fy)
        return (np.clip(result, 0, 1) * 255).astype(np.uint8)


# ─── FOMM wrapper ─────────────────────────────────────────────────────────────

class FOMMDIAModel(DIAModelBase):
    """
    First Order Motion Model.
    Clone: https://github.com/AliaksandrSiarohin/first-order-model
    Checkpoint: vox-cpk.pth.tar  (from their GitHub releases)

    Setup:
      git clone https://github.com/AliaksandrSiarohin/first-order-model ../first-order-model
      pip install torch torchvision pyyaml
    """

    def __init__(self, checkpoint_path: str, device: str = "cuda"):
        self._device = device
        self._size = 256
        self._num_kp = 10
        self._kp_detector = None
        self._generator = None
        self._load(checkpoint_path)

    def _load(self, checkpoint_path: str) -> None:
        import torch, yaml
        fomm_path = os.path.join(os.path.dirname(__file__), "..", "..", "first-order-model")
        fomm_path = os.path.abspath(fomm_path)
        if not os.path.isdir(fomm_path):
            if os.path.isfile((checkpoint_path)):
                raise FileNotFoundError(
                    f"first-order-model not found at {fomm_path}\n"
                    "Clone it:\n"
                    "  git clone https://github.com/AliaksandrSiarohin/first-order-model"
            )
        if fomm_path not in sys.path:
            sys.path.insert(0, fomm_path)

        from modules.keypoint_detector import KPDetector
        from modules.generator import OcclusionAwareGenerator

        with open(os.path.join(fomm_path, "config/vox-adv-256.yaml")) as f:
            cfg = yaml.safe_load(f)

        common = cfg["model_params"]["common_params"]
        kp_cfg = cfg["model_params"]["kp_detector_params"]
        gen_cfg = cfg["model_params"]["generator_params"]
        self._num_kp = common["num_kp"]

        self._kp_detector = KPDetector(
            **kp_cfg,
            estimate_jacobian=common["estimate_jacobian"],
            num_channels=common["num_channels"],
            num_kp=common["num_kp"]
            # scale_factor=gen_cfg["dense_motion_params"]["scale_factor"],
        ).to(self._device)

        self._generator = OcclusionAwareGenerator(
            **gen_cfg,
            num_channels=common["num_channels"],
            num_kp=common["num_kp"]
        ).to(self._device)

        ckpt = torch.load(checkpoint_path, map_location=self._device)
        self._kp_detector.load_state_dict(ckpt["kp_detector"])
        self._generator.load_state_dict(ckpt["generator"])
        self._kp_detector.eval()
        self._generator.eval()
        print(f"[FOMM] Loaded checkpoint: {checkpoint_path}  device={self._device}")

    @property
    def num_keypoints(self) -> int:
        return self._num_kp

    @property
    def input_size(self) -> Tuple[int, int]:
        return (self._size, self._size)

    def extract_keypoints(self, frame: np.ndarray):
        import torch
        with torch.no_grad():
            t = _gray_to_3ch_tensor(frame, self._size, self._device)
            out = self._kp_detector(t)
            kp = out["value"][0].cpu().numpy()
            jac = out["jacobian"][0].cpu().numpy() if "jacobian" in out else None
            return kp, jac, None

    def animate(self, source_frame, kp_source, kp_driving,
                jacobian_source=None, jacobian_driving=None, occlusion=None):
        import torch
        with torch.no_grad():
            src = _gray_to_3ch_tensor(source_frame, self._size, self._device)

            def _pack(kp, jac):
                d = {"value": torch.from_numpy(kp).unsqueeze(0).to(self._device)}
                if jac is not None:
                    d["jacobian"] = torch.from_numpy(jac).unsqueeze(0).to(self._device)
                return d

            out = self._generator(src, kp_source=_pack(kp_source, jacobian_source),
                                       kp_driving=_pack(kp_driving, jacobian_driving))
            return _tensor_to_gray(out["prediction"])


# ─── TPSM wrapper ─────────────────────────────────────────────────────────────

class TPSMDIAModel(DIAModelBase):
    """
    Thin-Plate Spline Motion Model (CVPR 2022).
    Better quality than FOMM for large motions and occlusions.

    Clone: https://github.com/yoyo-nb/Thin-Plate-Spline-Motion-Model
    Checkpoint: vox.pth.tar  (download from their Google Drive link in the README)

    Setup:
      git clone https://github.com/yoyo-nb/Thin-Plate-Spline-Motion-Model ../Thin-Plate-Spline-Motion-Model
      pip install torch torchvision pyyaml

    Usage:
      model = DIAModel.create_tpsm(
          checkpoint_path="checkpoints/vox.pth.tar",
          config="vox-256.yaml",     # or "taichi-256.yaml" / "ted-384.yaml"
          device="cuda",
      )

    Key differences from FOMM:
      - Uses 4 networks: inpainting, kp_detector, dense_motion_network, avd_network
      - No Jacobians — TPS handles large deformations without them
      - Outputs are 3-channel (we convert to grayscale to match our interface)
      - Input resolution: 256×256 for vox/taichi, 384×384 for ted
    """

    def __init__(self, checkpoint_path: str, config: str = "vox-256.yaml",
                 device: str = "cuda"):
        self._device = device
        self._num_kp = 10          # TPSM default; overridden from config
        self._size = 256           # overridden from config
        self._inpainting = None
        self._kp_detector = None
        self._dense_motion = None
        self._avd_network = None
        self._load(checkpoint_path, config)

    def _load(self, checkpoint_path: str, config_name: str) -> None:
        import torch, yaml

        tpsm_path = os.path.join(
            os.path.dirname(__file__), "..", "..",
            "Thin-Plate-Spline-Motion-Model"
        )
        tpsm_path = os.path.abspath(tpsm_path)
        if not os.path.isdir(tpsm_path):
            raise FileNotFoundError(
                f"TPSM repo not found at {tpsm_path}\n"
                "Clone it:\n"
                "  git clone https://github.com/yoyo-nb/Thin-Plate-Spline-Motion-Model"
            )
        if tpsm_path not in sys.path:
            sys.path.insert(0, tpsm_path)

        # Resolve config path: accept bare name or full path
        if os.path.isabs(config_name) or os.path.exists(config_name):
            config_path = config_name
        else:
            config_path = os.path.join(tpsm_path, "config", config_name)
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config not found: {config_path}")

        with open(config_path) as f:
            cfg = yaml.safe_load(f)

        # Read resolution from config.
        # frame_shape can be null, absent, or [H, W, C] depending on the config version.
        # Fall-back order:
        #   1. dataset_params.frame_shape (if it's a non-null list)
        #   2. model_params.common_params.image_size (some configs put it here)
        #   3. Parse "256" / "384" from the config filename  (e.g. vox-256.yaml)
        #   4. Hard default: 256
        dataset_params = cfg.get("dataset_params", {})
        frame_shape = dataset_params.get("frame_shape")       # may be None
        if isinstance(frame_shape, (list, tuple)) and len(frame_shape) >= 1:
            self._size = int(frame_shape[0])
        else:
            # Try common_params.image_size
            cp = cfg.get("model_params", {}).get("common_params", {})
            if "image_size" in cp:
                self._size = int(cp["image_size"])
            else:
                # Parse from filename: "vox-256.yaml" -> 256, "ted-384.yaml" -> 384
                import re
                m = re.search(r"-(\d+)\.yaml$", config_name)
                self._size = int(m.group(1)) if m else 256
        print(f"[TPSM] Input resolution: {self._size}x{self._size}")

        model_params = cfg["model_params"]
        common = model_params["common_params"]

        # num_tps is the TPSM equivalent of num_kp.
        # Each TPS transformation contributes 5 control points → num_kp = num_tps * 5
        # but we store num_tps and let the networks figure out the rest.
        self._num_tps = common["num_tps"]           # e.g. 10
        self._num_kp  = self._num_tps * 5           # keypoint array length for our interface

        # Import TPSM modules (repo must be on sys.path)
        from modules.inpainting_network import InpaintingNetwork
        from modules.keypoint_detector import KPDetector
        from modules.dense_motion import DenseMotionNetwork
        from modules.avd_network import AVDNetwork

        # KPDetector takes only common_params (no separate kp_detector_params in vox-256.yaml)
        self._kp_detector = KPDetector(
            num_tps=common["num_tps"],
            num_channels=common["num_channels"],
        ).to(self._device)

        # InpaintingNetwork uses generator_params + common scalars
        self._inpainting = InpaintingNetwork(
            num_channels=common["num_channels"],
            block_expansion=model_params["generator_params"]["block_expansion"],
            max_features=model_params["generator_params"]["max_features"],
            num_down_blocks=model_params["generator_params"]["num_down_blocks"],
            multi_mask=common.get("multi_mask", True),
        ).to(self._device)

        # DenseMotionNetwork uses dense_motion_params + common scalars
        self._dense_motion = DenseMotionNetwork(
            num_tps=common["num_tps"],
            num_channels=common["num_channels"],
            bg=common.get("bg", False),
            **model_params["dense_motion_params"],
        ).to(self._device)

        # AVDNetwork uses avd_network_params + num_tps
        self._avd_network = AVDNetwork(
            num_tps=common["num_tps"],
            **model_params["avd_network_params"],
        ).to(self._device)

        # Load checkpoint weights
        ckpt = torch.load(checkpoint_path, map_location=self._device)
        self._kp_detector.load_state_dict(ckpt["kp_detector"])
        self._inpainting.load_state_dict(ckpt["inpainting_network"])
        self._dense_motion.load_state_dict(ckpt["dense_motion_network"])
        if "avd_network" in ckpt:
            self._avd_network.load_state_dict(ckpt["avd_network"])
        else:
            print("[TPSM] Warning: checkpoint has no avd_network weights — "
                  "relative keypoint normalisation will be approximate")

        self._kp_detector.eval()
        self._inpainting.eval()
        self._dense_motion.eval()
        self._avd_network.eval()

        print(f"[TPSM] Loaded  checkpoint={checkpoint_path}  "
              f"config={config_name}  size={self._size}  "
              f"num_tps={self._num_tps}  device={self._device}")

    @property
    def num_keypoints(self) -> int:
        return self._num_kp

    @property
    def input_size(self) -> Tuple[int, int]:
        return (self._size, self._size)

    def extract_keypoints(self, frame: np.ndarray):
        """
        Returns fg_kp: (num_tps, 5, 2) reshaped to (num_tps*5, 2) float32.
        No Jacobians — TPSM doesn't use them.
        """
        import torch
        with torch.no_grad():
            t = _gray_to_3ch_tensor(frame, self._size, self._device)
            out = self._kp_detector(t)
            # fg_kp shape from TPSM: (1, num_tps, 5, 2) or (1, num_tps*5, 2)
            # flatten to (num_tps*5, 2) for our interface
            kp = out["fg_kp"][0].reshape(-1, 2).cpu().numpy()
            return kp, None, None

    def animate(self, source_frame, kp_source, kp_driving,
                jacobian_source=None, jacobian_driving=None, occlusion=None):
        """
        Run TPSM inference. Jacobians are ignored (TPSM doesn't use them).
        Returns (H, W) uint8 grayscale.
        """
        import torch
        with torch.no_grad():
            src = _gray_to_3ch_tensor(source_frame, self._size, self._device)

            # Re-pack flat (N, 2) arrays back to TPSM's expected dict format
            def _pack(kp_flat):
                # Reshape (num_tps*5, 2) → (1, num_tps, 5, 2) for TPSM internals,
                # or keep as (1, N, 2) — TPSM KPDetector stores as (1, num_tps, 5, 2)
                t = torch.from_numpy(kp_flat).reshape(
                    1, self._num_tps, -1, 2
                ).to(self._device)
                return {"fg_kp": t}

            kp_s = _pack(kp_source)
            kp_d = _pack(kp_driving)

            # AVDNetwork normalises driving KPs relative to source
            kp_norm = self._avd_network(kp_s, kp_d)

            # DenseMotionNetwork computes optical flow field
            dense_motion = self._dense_motion(
                source_image=src,
                kp_driving=kp_norm,
                kp_source=kp_s,
                bg_param=None,
                dropout_flag=False,
            )

            # InpaintingNetwork renders the final frame
            out = self._inpainting(src, dense_motion)

            return _tensor_to_gray(out["prediction"])


# ─── Factory ─────────────────────────────────────────────────────────────────

class DIAModel:
    """Factory for all DIA backends."""

    @staticmethod
    def create_stub(num_keypoints: int = 20, size: int = 256) -> StubDIAModel:
        """Numpy-only stub. No GPU or PyTorch needed."""
        return StubDIAModel(num_kp=num_keypoints, size=size)

    @staticmethod
    def create_fomm(checkpoint_path: str, device: str = "cuda") -> FOMMDIAModel:
        """
        First Order Motion Model.
        Requires first-order-model cloned one level above this repo.
        Checkpoint: vox-cpk.pth.tar
        """
        return FOMMDIAModel(checkpoint_path=checkpoint_path, device=device)

    @staticmethod
    def create_tpsm(
        checkpoint_path: str,
        config: str = "vox-256.yaml",
        device: str = "cuda",
    ) -> TPSMDIAModel:
        """
        Thin-Plate Spline Motion Model (CVPR 2022).
        Better quality than FOMM. Requires TPSM repo + checkpoint.

        Steps:
          1. git clone https://github.com/yoyo-nb/Thin-Plate-Spline-Motion-Model
             (clone it as a sibling of this repo, i.e. ../Thin-Plate-Spline-Motion-Model)
          2. Download checkpoint from the Google Drive link in their README:
               vox.pth.tar      for talking-head video (VoxCeleb)
               taichi.pth.tar   for body motion (TaiChi)
               ted.pth.tar      for TED talks (384x384)
          3. Pass the matching config name:
               "vox-256.yaml" / "taichi-256.yaml" / "ted-384.yaml"

        Example:
          model = DIAModel.create_tpsm(
              checkpoint_path="checkpoints/vox.pth.tar",
              config="vox-256.yaml",
              device="cuda",      # or "cpu" if no GPU
          )
        """
        return TPSMDIAModel(checkpoint_path=checkpoint_path, config=config, device=device)
