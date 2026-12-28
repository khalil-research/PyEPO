"""Standalone CVRP inference wrapper for the pretrained L2R model.

The wrapper reproduces the greedy rollout in ``Tester.py`` without logging,
dataset evaluation, tqdm, or unconditional CUDA statistics. It does not
modify L2R's models, environment, or training objective.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from env import CVRPEnv
from model import CVRPLowerModel, CVRPUpperModel


class L2RSolver:
    """Greedy CVRP solver backed by the pretrained L2R checkpoint.

    Model and environment parameters come from the actual L2R sources:
    ``args.py`` defaults, ``test.py``'s ``model_params`` construction, the
    CVRP entry of ``test_config.py``, and the tensor shapes in the checkpoint.

    After every successful :meth:`solve`, these attributes describe the last
    rollout and are useful for diagnostics:

    - ``last_routes``: routes in original node indexing, e.g. ``[0, 1, 3, 0]``.
    - ``last_selected_sequence``: raw node sequence from the environment.
    - ``last_normalized_distance``: travel distance returned by the environment
      on its normalized coordinates (the positive magnitude of ``reward``).
    - ``last_coordinate_scale``: uniform positive scale ``s`` used to normalize
      coordinates; original distance is ``last_normalized_distance * s``.
    - ``last_coordinate_offset``: translation vector subtracted before scaling.
    """

    # Sources: args.py defaults (embedding_dim, decoder_layer_num,
    # ff_hidden_dim, logit_clipping), test.py model_params, and the CVRP entry
    # of test_config.py (lower_neighbors_num). The checkpoint shapes also match
    # embedding_dim=128, decoder_layer_num=6, ff_hidden_dim=512.
    _EMBEDDING_DIM = 128
    _DECODER_LAYER_NUM = 6
    _FF_HIDDEN_DIM = 512
    _LOGIT_CLIPPING = 10.0
    _LOWER_NEIGHBORS_NUM = 50
    _REDUCTION_PERCENTAGE = 0.1

    def __init__(self, checkpoint_path: Any, device: Any = "cpu") -> None:
        path = Path(checkpoint_path).expanduser()
        if not path.is_absolute() and not path.exists():
            # Also allow paths relative to the L2R root when called elsewhere.
            candidate = Path(__file__).resolve().parent / path
            if candidate.exists():
                path = candidate
        if not path.is_file():
            raise FileNotFoundError(f"L2R checkpoint not found: {checkpoint_path}")

        try:
            self.device = torch.device(device)
        except (RuntimeError, TypeError) as exc:
            raise ValueError(f"invalid device: {device!r}") from exc
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("device requests CUDA, but CUDA is not available")

        model_params: Dict[str, Any] = {
            "embedding_dim": self._EMBEDDING_DIM,
            "sqrt_embedding_dim": self._EMBEDDING_DIM ** 0.5,
            "logit_clipping": self._LOGIT_CLIPPING,
            "decoder_layer_num": self._DECODER_LAYER_NUM,
            "ff_hidden_dim": self._FF_HIDDEN_DIM,
            "eval_type": "greedy",
            "device": self.device,
        }

        self.upper_model = CVRPUpperModel(**model_params).to(self.device)
        self.lower_model = CVRPLowerModel(**model_params).to(self.device)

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

        # CVRPEnv only needs these parameters during construction; problem_size
        # is set for each solve so one solver can serve different instance sizes.
        env_params: Dict[str, Any] = {
            "problem": "cvrp",
            "lower_neighbors_num": self._LOWER_NEIGHBORS_NUM,
            "reduction_percentage": self._REDUCTION_PERCENTAGE,
            "distribution": "uniform",
            "device": self.device,
        }
        self.env = CVRPEnv(**env_params)

        self.last_routes: List[List[int]] | None = None
        self.last_selected_sequence: List[int] | None = None
        self.last_normalized_distance: float | None = None
        self.last_coordinate_scale: float | None = None
        self.last_coordinate_offset: np.ndarray | None = None

    @staticmethod
    def _as_numpy(value: Any, name: str) -> np.ndarray:
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        try:
            return np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a numeric array-like object") from exc

    @classmethod
    def _validate_inputs(cls, coords: Any, demands: Any, capacity: Any):
        coords_arr = cls._as_numpy(coords, "coords")
        if coords_arr.ndim != 2 or coords_arr.shape[1] != 2:
            raise ValueError(f"coords must have shape (N, 2), got {coords_arr.shape}")
        if coords_arr.shape[0] < 2:
            raise ValueError("coords must include the depot and at least one customer")
        if not np.isfinite(coords_arr).all():
            raise ValueError("coords must contain only finite values")

        demands_arr = cls._as_numpy(demands, "demands")
        expected = coords_arr.shape[0] - 1
        if demands_arr.ndim != 1 or demands_arr.shape[0] != expected:
            raise ValueError(
                f"demands must have shape ({expected},), got {demands_arr.shape}"
            )
        if not np.isfinite(demands_arr).all():
            raise ValueError("demands must contain only finite values")
        if np.any(demands_arr < 0):
            raise ValueError("demands must be non-negative")

        cap_arr = cls._as_numpy(capacity, "capacity")
        if cap_arr.ndim != 0:
            raise ValueError("capacity must be a scalar")
        cap = float(cap_arr)
        if not math.isfinite(cap) or cap <= 0:
            raise ValueError("capacity must be a finite positive scalar")
        if np.any(demands_arr > cap):
            raise ValueError("each customer demand must not exceed capacity")

        return coords_arr, demands_arr, cap

    @staticmethod
    def _routes_from_sequence(sequence: List[int], num_customers: int) -> List[List[int]]:
        if not sequence or sequence[0] != 0 or sequence[-1] != 0:
            raise RuntimeError("L2R selected sequence must start and end at depot 0")
        customers = [node for node in sequence if node != 0]
        if len(customers) != num_customers or sorted(customers) != list(range(1, num_customers + 1)):
            raise RuntimeError("L2R selected sequence must visit every customer exactly once")

        routes: List[List[int]] = []
        current = [0]
        for node in sequence[1:]:
            if node == 0:
                if len(current) == 1:
                    raise RuntimeError("L2R selected sequence contains an empty route")
                current.append(0)
                routes.append(current)
                current = [0]
            else:
                current.append(node)
        if current != [0] or not routes:
            raise RuntimeError("L2R route extraction did not finish at a non-empty route")
        return routes

    def solve(self, coords: Any, demands: Any, capacity: Any) -> List[List[int]]:
        """Solve one CVRP instance with greedy L2R decoding.

        Args:
            coords: Array-like ``(N, 2)``; node 0 is the depot.
            demands: Array-like ``(N - 1,)``; demands of customers 1..N-1.
            capacity: Positive scalar vehicle capacity.

        Returns:
            A list of routes in original node indices, each starting and ending
            at depot 0, for example ``[[0, 1, 3, 0], [0, 2, 4, 0]]``.
        """
        self.last_routes = None
        self.last_selected_sequence = None
        self.last_normalized_distance = None
        self.last_coordinate_scale = None
        self.last_coordinate_offset = None

        coords_arr, demands_arr, cap = self._validate_inputs(coords, demands, capacity)
        num_customers = coords_arr.shape[0] - 1

        # Match Tester_Bench.py's coordinate normalization: one translation
        # vector (per-axis minimum) and one uniform positive scale (the larger
        # coordinate range). Never scale x and y independently.
        xy_min = coords_arr.min(axis=0)
        xy_max = coords_arr.max(axis=0)
        scale = float(np.max(xy_max - xy_min))
        if not np.isfinite(scale):
            raise ValueError("coordinate range is not finite")
        if scale <= 0.0:
            scale = 1.0
        normalized_xy = (coords_arr - xy_min) / scale
        if not np.isfinite(normalized_xy).all():
            raise ValueError("normalized coordinates are not finite")

        # CVRPEnv expects demands already normalized by vehicle capacity.
        normalized_demands = np.clip(demands_arr / cap, 0.0, 1.0)

        validation_data = {
            "depot_xy": torch.from_numpy(
                np.ascontiguousarray(normalized_xy[:1], dtype=np.float32)
            ).unsqueeze(0),
            "node_xy": torch.from_numpy(
                np.ascontiguousarray(normalized_xy[1:], dtype=np.float32)
            ).unsqueeze(0),
            "node_demand": torch.from_numpy(
                np.ascontiguousarray(normalized_demands, dtype=np.float32)
            ).unsqueeze(0),
        }

        # The environment needs at most one depot step before the first
        # customer, one step per customer, and one depot step per route: the
        # theoretical worst case is 1 + 2 * num_customers. Leave a small guard.
        max_steps = 2 * num_customers + 2

        self.upper_model.eval()
        self.lower_model.eval()
        self.upper_model.set_decoder_method("greedy")
        self.lower_model.set_decoder_method("greedy")

        with torch.no_grad():
            self.env.env_params["problem_size"] = num_customers
            self.env.load_problems(
                batch_size=1,
                problem_size=num_customers,
                validation_data=validation_data,
                device=self.device,
            )
            reset_state, _, _ = self.env.reset()

            self.upper_model.pre_forward(reset_state=reset_state)

            # Same rollout as Tester._test_one_batch, minus logging/evaluation
            # and CUDA-only memory statistics.
            state, reward, done = self.env.pre_step()
            done = bool(done)
            steps = 0
            while not done:
                if steps >= max_steps:
                    raise RuntimeError(
                        f"L2R inference exceeded {max_steps} steps for "
                        f"{num_customers} customers; aborting"
                    )
                if state.current_node is not None:
                    state = self.env.get_upper_input()
                    upper_scores, _, _ = self.upper_model(state)
                    self.env.update_cur_scores(upper_scores=upper_scores)

                state = self.env.get_lower_transformed_neighbors()
                selected, _ = self.lower_model(state)
                # CVRPLowerModel returns CPU zeros for the first depot move.
                selected = selected.to(self.device)
                state, reward, done = self.env.step(selected)
                done = bool(done)
                steps += 1

            if reward is None:
                raise RuntimeError("L2R environment finished without a travel-distance reward")
            sequence = [
                int(node) for node in self.env.selected_node_list[0].detach().cpu().tolist()
            ]
            normalized_distance = float(
                (-reward.detach().float().mean()).cpu().item()
            )

        routes = self._routes_from_sequence(sequence, num_customers)
        if not math.isfinite(normalized_distance) or normalized_distance < 0.0:
            raise RuntimeError(f"invalid L2R travel distance: {normalized_distance}")

        self.last_routes = routes
        self.last_selected_sequence = sequence
        self.last_normalized_distance = normalized_distance
        self.last_coordinate_scale = scale
        self.last_coordinate_offset = xy_min.copy()
        return routes
