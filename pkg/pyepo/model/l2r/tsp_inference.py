"""Greedy TSP inference backed by the pretrained L2R neural solver.

This module adapts a single TSP instance to the real ``TSPEnv`` /
``TSPUpperModel`` / ``TSPLowerModel`` classes from the L2R checkout and
reproduces L2R's native greedy rollout. It neither modifies L2R's network nor
uses its CUDA-only ``Tester`` memory statistics, so inference runs on CPU.
"""

from __future__ import annotations

import importlib
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

_L2R_MODULE_NAMES = ("env", "inference", "model", "problem", "utils")
_L2R_IMPORT_LOCK = threading.RLock()
_L2R_TSP_CLASS_CACHE: Dict[str, Tuple[type, type, type]] = {}


class L2RTSPInferenceError(RuntimeError):
    """Raised when the native L2R TSP rollout fails to return a valid tour."""


def _load_l2r_tsp_classes(l2r_root: Path) -> Tuple[type, type, type]:
    """Import L2R's TSP classes without exposing its generic top-level packages.

    L2R uses top-level packages called ``env``, ``model`` and ``problem``.
    They are temporarily hidden while importing so they cannot shadow other
    modules in the host process (including PyEPO's own ``model`` package).
    The resulting class objects are cached per L2R checkout.
    """
    root = str(l2r_root.resolve())
    with _L2R_IMPORT_LOCK:
        cached = _L2R_TSP_CLASS_CACHE.get(root)
        if cached is not None:
            return cached

        saved = {
            name: module
            for name, module in list(sys.modules.items())
            if name.split(".", 1)[0] in _L2R_MODULE_NAMES
        }
        for name in saved:
            sys.modules.pop(name, None)

        sys.path.insert(0, root)
        try:
            env_module = importlib.import_module("env")
            model_module = importlib.import_module("model")
            env_cls = getattr(env_module, "TSPEnv")
            upper_cls = getattr(model_module, "TSPUpperModel")
            lower_cls = getattr(model_module, "TSPLowerModel")
        except Exception as exc:
            raise ImportError(
                f"Failed to import L2R TSP classes from {root}: {exc}"
            ) from exc
        finally:
            for name in list(sys.modules):
                if name.split(".", 1)[0] in _L2R_MODULE_NAMES:
                    sys.modules.pop(name, None)
            sys.modules.update(saved)
            try:
                sys.path.remove(root)
            except ValueError:
                pass

        classes = (env_cls, upper_cls, lower_cls)
        _L2R_TSP_CLASS_CACHE[root] = classes
        return classes


class L2RTSPInference:
    """Run the pretrained L2R TSP models on one 2D instance.

    The model parameters follow the L2R sources: ``args.py`` defaults,
    ``test.py``'s ``model_params`` and the TSP entry of ``test_config.py``.
    Coordinates are adapted to L2R with one uniform scale (never separate
    x/y scales), and distances reported by L2R are on those adapted
    coordinates, not on the original PyEPO cost vector.

    After a successful :meth:`solve`, diagnostics are available as attributes:

    - ``last_tour``: node sequence of the Hamiltonian tour;
    - ``last_model_coords``: coordinates passed to L2R (``(N, 2)``);
    - ``last_coordinate_offset`` / ``last_coordinate_scale``: affine map
      ``model_coords = (coords - offset) / scale``;
    - ``last_normalized_distance``: closed-tour length on model coordinates;
    - ``last_l2r_input``: the validation dictionary handed to ``TSPEnv``.
    """

    _EMBEDDING_DIM = 128
    _DECODER_LAYER_NUM = 6
    _FF_HIDDEN_DIM = 512
    _LOGIT_CLIPPING = 10.0
    _LOWER_NEIGHBORS_NUM = 20
    _REDUCTION_PERCENTAGE = 0.1

    def __init__(
        self,
        checkpoint_path: Any,
        *,
        l2r_root: Any,
        device: Any = "cpu",
    ) -> None:
        root = Path(l2r_root).expanduser().resolve()
        path = Path(checkpoint_path).expanduser()
        if not path.is_absolute():
            candidate = root / path
            path = candidate if candidate.exists() else Path.cwd() / path
        if not path.is_file():
            raise FileNotFoundError(f"L2R TSP checkpoint not found: {checkpoint_path}")

        try:
            self.device = torch.device(device)
        except (RuntimeError, TypeError) as exc:
            raise ValueError(f"invalid device: {device!r}") from exc
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("device requests CUDA, but CUDA is not available")

        env_cls, upper_cls, lower_cls = _load_l2r_tsp_classes(root)
        model_params: Dict[str, Any] = {
            "embedding_dim": self._EMBEDDING_DIM,
            "sqrt_embedding_dim": self._EMBEDDING_DIM ** 0.5,
            "logit_clipping": self._LOGIT_CLIPPING,
            "decoder_layer_num": self._DECODER_LAYER_NUM,
            "ff_hidden_dim": self._FF_HIDDEN_DIM,
            "eval_type": "greedy",
            "device": self.device,
        }
        self.upper_model = upper_cls(**model_params).to(self.device)
        self.lower_model = lower_cls(**model_params).to(self.device)

        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        required = ("upper_model_state_dict", "lower_model_state_dict")
        if not isinstance(checkpoint, dict) or any(key not in checkpoint for key in required):
            raise ValueError(
                "checkpoint must contain upper_model_state_dict and lower_model_state_dict"
            )
        self.upper_model.load_state_dict(checkpoint["upper_model_state_dict"])
        self.lower_model.load_state_dict(checkpoint["lower_model_state_dict"])
        self.upper_model.eval()
        self.lower_model.eval()

        env_params: Dict[str, Any] = {
            "problem": "tsp",
            "lower_neighbors_num": self._LOWER_NEIGHBORS_NUM,
            "reduction_percentage": self._REDUCTION_PERCENTAGE,
            "distribution": "uniform",
            "device": self.device,
        }
        self.env = env_cls(**env_params)

        self.last_tour: List[int] | None = None
        self.last_model_coords: np.ndarray | None = None
        self.last_coordinate_offset: np.ndarray | None = None
        self.last_coordinate_scale: float | None = None
        self.last_normalized_distance: float | None = None
        self.last_l2r_input: Dict[str, torch.Tensor] | None = None

    @staticmethod
    def _as_numpy(value: Any, name: str) -> np.ndarray:
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        try:
            return np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a numeric array-like object") from exc

    @classmethod
    def _validate_coords(cls, coords: Any) -> np.ndarray:
        array = cls._as_numpy(coords, "coords")
        if array.ndim != 2 or array.shape[1] != 2:
            raise ValueError(f"coords must have shape (N, 2), got {array.shape}")
        if array.shape[0] < 3:
            raise ValueError("coords must contain at least three TSP nodes")
        if not np.isfinite(array).all():
            raise ValueError("coords must contain only finite values")
        return array

    @staticmethod
    def _validate_tour(tour: Any, num_nodes: int) -> List[int]:
        if not isinstance(tour, (list, tuple)):
            raise L2RTSPInferenceError("L2R returned a tour that is not a node sequence")
        nodes = []
        for node in tour:
            if isinstance(node, (bool, np.bool_)):
                raise L2RTSPInferenceError("L2R tour contains a boolean node index")
            try:
                integer = int(node)
            except (TypeError, ValueError) as exc:
                raise L2RTSPInferenceError("L2R tour contains a non-integer node index") from exc
            if integer != node:
                raise L2RTSPInferenceError("L2R tour contains a non-integer node index")
            nodes.append(integer)
        if len(nodes) != num_nodes or sorted(nodes) != list(range(num_nodes)):
            raise L2RTSPInferenceError(
                "L2R tour must visit every node exactly once"
            )
        return nodes

    def solve(self, coords: Any) -> List[int]:
        """Return a Hamiltonian TSP tour in original node indices.

        Args:
            coords: Array-like ``(N, 2)`` with ``N >= 3``. Node ``i`` is row
                ``i``; there is no special depot node.
        """
        self.last_tour = None
        self.last_model_coords = None
        self.last_coordinate_offset = None
        self.last_coordinate_scale = None
        self.last_normalized_distance = None
        self.last_l2r_input = None

        coords_arr = self._validate_coords(coords)
        num_nodes = coords_arr.shape[0]
        xy_min = coords_arr.min(axis=0)
        xy_max = coords_arr.max(axis=0)
        scale = float(np.max(xy_max - xy_min))
        if not np.isfinite(scale) or scale <= 0.0:
            scale = 1.0
        model_coords = (coords_arr - xy_min) / scale
        if not np.isfinite(model_coords).all():
            raise L2RTSPInferenceError("coordinate normalization produced non-finite values")
        model_coords = np.ascontiguousarray(model_coords, dtype=np.float64)
        node_xy = torch.from_numpy(
            np.ascontiguousarray(model_coords, dtype=np.float32)
        ).unsqueeze(0).to(self.device)

        self.upper_model.eval()
        self.lower_model.eval()
        self.upper_model.set_decoder_method("greedy")
        self.lower_model.set_decoder_method("greedy")
        validation_data = {"node_xy": node_xy}
        self.env.load_problems(
            batch_size=1,
            problem_size=num_nodes,
            validation_data=validation_data,
            device=self.device,
        )
        reset_state, _, _ = self.env.reset()

        with torch.no_grad():
            self.upper_model.pre_forward(reset_state=reset_state)
            state, reward, done = self.env.pre_step()
            steps = 0
            while not done:
                if state.current_node is not None:
                    state = self.env.get_upper_input()
                    upper_scores, _, _ = self.upper_model(state)
                    self.env.update_cur_scores(upper_scores)
                state = self.env.get_lower_transformed_neighbors()
                selected, _ = self.lower_model(state)
                selected = selected.to(self.device)
                state, reward, done = self.env.step(selected)
                steps += 1
                if steps > num_nodes:
                    raise L2RTSPInferenceError(
                        "L2R TSP rollout did not finish within one visit per node"
                    )

        if reward is None or self.env.selected_node_list is None:
            raise L2RTSPInferenceError("L2R TSP rollout finished without a reward")
        tour = self._validate_tour(
            self.env.selected_node_list[0].detach().cpu().tolist(), num_nodes
        )
        normalized_distance = float(
            (-reward.detach().float().mean()).cpu().item()
        )
        if not np.isfinite(normalized_distance) or normalized_distance < 0.0:
            raise L2RTSPInferenceError("L2R TSP rollout returned an invalid distance")

        self.last_tour = list(tour)
        self.last_model_coords = model_coords.copy()
        self.last_coordinate_offset = xy_min.copy()
        self.last_coordinate_scale = scale
        self.last_normalized_distance = normalized_distance
        self.last_l2r_input = validation_data
        return list(tour)
