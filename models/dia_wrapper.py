"""
NIER DIA Model Wrapper - RGB Version
All models operate on RGB (H, W, 3) uint8 frames.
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
        frame: np.ndarray,              # (H, W, 3) uint8 RGB
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        ...
    
    @abstractmethod
    def animate(
        self,
        source_frame: np.ndarray,       # (H, W, 3) uint8 RGB
        kp_source: np.ndarray,
        kp_driving: np.ndarray,
        jacobian_source: Optional[np.ndarray] = None,
        jacobian_driving: Optional[np.ndarray] = None,
        occlusion: Optional[np.ndarray] = None,
    ) -> np.ndarray:                    # (H, W, 3) uint8 RGB
        ...
    
    @property
    @abstractmethod
    def num_keypoints(self) -> int: ...
    
    @property
    @abstractmethod
    def input_size(self) -> Tuple[int, int]: ...


# ─── Shared preprocessing helpers ────────────────────────────────────────────

def _rgb_to_tensor(frame: np.ndarray, size: int, device):
    """Convert (H, W, 3) uint8 RGB to (1, 3, size, size) float32 tensor."""
    import torch
    from PIL import Image
    img = Image.fromarray(frame.astype(np.uint8))  # RGB already
    img = img.resize((size, size), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0  # (size, size, 3)
    arr = arr.transpose(2, 0, 1)                   # (3, size, size)
    return torch.from_numpy(arr).unsqueeze(0).to(device)


def _tensor_to_rgb(tensor) -> np.ndarray:
    """Convert (1, 3, H, W) float32 tensor to (H, W, 3) uint8 RGB."""
    arr = tensor[0].permute(1, 2, 0).cpu().numpy()  # (H, W, 3)
    return (np.clip(arr, 0, 1) * 255).astype(np.uint8)


# ─── Stub model (numpy only) ─────────────────────────────────────────────────

class StubDIAModel(DIAModelBase):
    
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
        # Convert RGB to grayscale for saliency computation
        gray = np.dot(frame[..., :3], [0.299, 0.587, 0.114]).astype(np.uint8)
        img = Image.fromarray(gray, mode="L")
        img = img.resize((self._size, self._size), Image.BILINEAR)
        gray_f = np.array(img, dtype=np.float32) / 255.0

        gy = np.diff(gray_f, axis=0, prepend=gray_f[:1])
        gx = np.diff(gray_f, axis=1, prepend=gray_f[:, :1])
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
        # source_frame is RGB (H,W,3)
        img = Image.fromarray(source_frame.astype(np.uint8))
        img = img.resize((self._size, self._size), Image.LANCZOS)
        src = np.array(img, dtype=np.float32) / 255.0  # (H, W, 3)

        displacement = kp_driving - kp_source
        H, W = self._size, self._size
        gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
        gx = gx / (W / 2) - 1.0
        gy = gy / (H / 2) - 1.0

        # Compute flow for each channel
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

        result = np.zeros((H, W, 3), dtype=np.float32)
        for c in range(3):
            result[:, :, c] = (
                src[y0, x0, c] * (1 - fx) * (1 - fy)
                + src[y0, x1, c] * fx * (1 - fy)
                + src[y1, x0, c] * (1 - fx) * fy
                + src[y1, x1, c] * fx * fy
            )
        return (np.clip(result, 0, 1) * 255).astype(np.uint8)


# ─── FOMM wrapper ─────────────────────────────────────────────────────────────

class FOMMDIAModel(DIAModelBase):
    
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
            raise FileNotFoundError(f"first-order-model not found at {fomm_path}")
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

    @property
    def num_keypoints(self) -> int:
        return self._num_kp

    @property
    def input_size(self) -> Tuple[int, int]:
        return (self._size, self._size)

    def extract_keypoints(self, frame: np.ndarray):
        import torch
        with torch.no_grad():
            t = _rgb_to_tensor(frame, self._size, self._device)
            out = self._kp_detector(t)
            kp = out["value"][0].cpu().numpy()
            jac = out["jacobian"][0].cpu().numpy() if "jacobian" in out else None
            return kp, jac, None

    def animate(self, source_frame, kp_source, kp_driving,
                jacobian_source=None, jacobian_driving=None, occlusion=None):
        import torch
        with torch.no_grad():
            src = _rgb_to_tensor(source_frame, self._size, self._device)

            def _pack(kp, jac):
                d = {"value": torch.from_numpy(kp).unsqueeze(0).to(self._device)}
                if jac is not None:
                    d["jacobian"] = torch.from_numpy(jac).unsqueeze(0).to(self._device)
                return d

            out = self._generator(src, kp_source=_pack(kp_source, jacobian_source),
                                       kp_driving=_pack(kp_driving, jacobian_driving))
            return _tensor_to_rgb(out["prediction"])


# ─── TPSM wrapper ─────────────────────────────────────────────────────────────

class TPSMDIAModel(DIAModelBase):
    
    def __init__(self, checkpoint_path: str, config: str = "vox-256.yaml",
                 device: str = "cuda"):
        self._device = device
        self._num_tps = 10
        self._num_kp = 50  # num_tps * 5
        self._size = 256
        self._inpainting = None
        self._kp_detector = None
        self._dense_motion = None
        self._avd_network = None
        self._load(checkpoint_path, config)

    def _load(self, checkpoint_path: str, config_name: str) -> None:
        import torch, yaml, re

        tpsm_path = os.path.join(
            os.path.dirname(__file__), "..", "..",
            "Thin-Plate-Spline-Motion-Model"
        )
        tpsm_path = os.path.abspath(tpsm_path)
        if not os.path.isdir(tpsm_path):
            raise FileNotFoundError(f"TPSM repo not found at {tpsm_path}")
        if tpsm_path not in sys.path:
            sys.path.insert(0, tpsm_path)

        if os.path.isabs(config_name) or os.path.exists(config_name):
            config_path = config_name
        else:
            config_path = os.path.join(tpsm_path, "config", config_name)

        with open(config_path) as f:
            cfg = yaml.safe_load(f)

        dataset_params = cfg.get("dataset_params", {})
        frame_shape = dataset_params.get("frame_shape")
        if isinstance(frame_shape, (list, tuple)) and len(frame_shape) >= 1:
            self._size = int(frame_shape[0])
        else:
            cp = cfg.get("model_params", {}).get("common_params", {})
            if "image_size" in cp:
                self._size = int(cp["image_size"])
            else:
                m = re.search(r"-(\d+)\.yaml$", config_name)
                self._size = int(m.group(1)) if m else 256

        model_params = cfg["model_params"]
        common = model_params["common_params"]
        self._num_tps = common["num_tps"]
        self._num_kp = self._num_tps * 5

        from modules.inpainting_network import InpaintingNetwork
        from modules.keypoint_detector import KPDetector
        from modules.dense_motion import DenseMotionNetwork
        from modules.avd_network import AVDNetwork

        self._kp_detector = KPDetector(
            num_tps=common["num_tps"],
            num_channels=common["num_channels"],
        ).to(self._device)

        self._inpainting = InpaintingNetwork(
            num_channels=common["num_channels"],
            block_expansion=model_params["generator_params"]["block_expansion"],
            max_features=model_params["generator_params"]["max_features"],
            num_down_blocks=model_params["generator_params"]["num_down_blocks"],
            multi_mask=common.get("multi_mask", True),
        ).to(self._device)

        self._dense_motion = DenseMotionNetwork(
            num_tps=common["num_tps"],
            num_channels=common["num_channels"],
            bg=common.get("bg", False),
            **model_params["dense_motion_params"],
        ).to(self._device)

        self._avd_network = AVDNetwork(
            num_tps=common["num_tps"],
            **model_params["avd_network_params"],
        ).to(self._device)

        ckpt = torch.load(checkpoint_path, map_location=self._device)
        self._kp_detector.load_state_dict(ckpt["kp_detector"])
        self._inpainting.load_state_dict(ckpt["inpainting_network"])
        self._dense_motion.load_state_dict(ckpt["dense_motion_network"])
        if "avd_network" in ckpt:
            self._avd_network.load_state_dict(ckpt["avd_network"])

        self._kp_detector.eval()
        self._inpainting.eval()
        self._dense_motion.eval()
        self._avd_network.eval()

    @property
    def num_keypoints(self) -> int:
        return self._num_kp

    @property
    def input_size(self) -> Tuple[int, int]:
        return (self._size, self._size)

    def extract_keypoints(self, frame: np.ndarray):
        import torch
        with torch.no_grad():
            t = _rgb_to_tensor(frame, self._size, self._device)
            out = self._kp_detector(t)
            kp = out["fg_kp"][0].reshape(-1, 2).cpu().numpy()
            return kp, None, None

    def animate(self, source_frame, kp_source, kp_driving,
                jacobian_source=None, jacobian_driving=None, occlusion=None):
        import torch
        with torch.no_grad():
            src = _rgb_to_tensor(source_frame, self._size, self._device)

            def _pack(kp_flat):
                t = torch.from_numpy(kp_flat).reshape(
                    1, self._num_tps, -1, 2
                ).to(self._device)
                return {"fg_kp": t}

            kp_s = _pack(kp_source)
            kp_d = _pack(kp_driving)
            kp_norm = self._avd_network(kp_s, kp_d)
            dense_motion = self._dense_motion(src, kp_norm, kp_s, None, False)
            out = self._inpainting(src, dense_motion)
            return _tensor_to_rgb(out["prediction"])


# ─── Factory ─────────────────────────────────────────────────────────────────

class DIAModel:
    
    @staticmethod
    def create_stub(num_keypoints: int = 20, size: int = 256) -> StubDIAModel:
        return StubDIAModel(num_kp=num_keypoints, size=size)

    @staticmethod
    def create_fomm(checkpoint_path: str, device: str = "cuda") -> FOMMDIAModel:
        return FOMMDIAModel(checkpoint_path=checkpoint_path, device=device)

    @staticmethod
    def create_tpsm(
        checkpoint_path: str,
        config: str = "vox-256.yaml",
        device: str = "cuda",
    ) -> TPSMDIAModel:
        return TPSMDIAModel(checkpoint_path=checkpoint_path, config=config, device=device)