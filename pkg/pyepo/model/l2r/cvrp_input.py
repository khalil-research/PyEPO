"""CVRP input adapter for the official L2R CVRP environment.

This module owns the small, pure data conversions that happen before the
neural solver:

* one global translation and one *uniform* positive scale for all 2D
  coordinates (the depot is included);
* demand normalization by vehicle capacity, with the raw demands retained;
* construction of the three tensors expected by ``CVRPEnv.load_problems``.

It deliberately does not compute the Lower Model's dynamic relative demand
(``normalized_demand / current_load``) or modify the original optimization
cost matrix.  Those belong to the solver and to the objective evaluation,
respectively.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "GlobalNormalization",
    "NormalizedDemands",
    "CVRPInput",
    "normalize_coordinates",
    "normalize_global_coordinates",
    "normalize_demands",
    "prepare_cvrp_input",
]


def _validate_coordinates(coords: Any) -> np.ndarray:
    """Return a float64 copy of coordinates with shape ``(N, 2)``, N >= 2."""
    try:
        array = np.asarray(coords)
    except (TypeError, ValueError) as exc:
        raise ValueError("coords must be a numeric array of shape (N, 2).") from exc
    if (
        not np.issubdtype(array.dtype, np.number)
        or np.issubdtype(array.dtype, np.complexfloating)
        or np.issubdtype(array.dtype, np.bool_)
    ):
        raise ValueError("coords must contain real numbers.")
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(
            f"coords must have shape (N, 2), got {array.shape}."
        )
    if array.shape[0] < 2:
        raise ValueError("coords must include the depot and at least one customer.")
    values = np.asarray(array, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("coords must contain only finite values.")
    return values.copy()


@dataclass(frozen=True)
class GlobalNormalization:
    """Result of one global, uniform coordinate normalization.

    ``offset`` is the per-axis minimum of the original coordinates and
    ``scale`` is the larger of the two coordinate spans.  The same ``scale``
    is used for both axes:

    ``normalized_coordinates = (coordinates - offset) / scale``

    For degenerate coordinates (all points equal), ``scale`` is the
    convention ``1.0`` (matching L2R's own zero-range guard), the offset is
    that common point and all normalized coordinates are zero.
    """

    coordinates: np.ndarray
    normalized_coordinates: np.ndarray
    offset: np.ndarray
    scale: float
    degenerate: bool

    @property
    def coords(self) -> np.ndarray:
        return self.coordinates

    @property
    def normalized_coords(self) -> np.ndarray:
        return self.normalized_coordinates

    @property
    def minimum(self) -> np.ndarray:
        return self.offset


def normalize_global_coordinates(coords: Any) -> GlobalNormalization:
    """Normalize CVRP coordinates (including Depot) without distorting angles.

    The node order is preserved, including node 0 as the depot.  No axis is
    scaled independently and the normalized depot is not forced to the
    origin; it receives the same transformation as every other node.
    """
    values = _validate_coordinates(coords)
    offset = values.min(axis=0)
    spans = values.max(axis=0) - offset
    scale = float(np.max(spans))
    if not math.isfinite(scale):
        raise ValueError("coordinate range is not finite.")
    degenerate = scale == 0.0
    if degenerate:
        scale = 1.0
    normalized = (values - offset) / scale
    if not np.isfinite(normalized).all():
        raise ValueError("normalized coordinates are not finite.")
    return GlobalNormalization(
        coordinates=values,
        normalized_coordinates=normalized,
        offset=np.asarray(offset, dtype=np.float64).copy(),
        scale=scale,
        degenerate=degenerate,
    )


# Compatibility-friendly short name.  The explicit name above is preferred
# when it is important to distinguish this global normalization from L2R's
# local neighborhood normalization in CVRPEnv.data_transform.
normalize_coordinates = normalize_global_coordinates


class NormalizedDemands(np.ndarray):
    """Tagged ``ndarray`` of capacity-normalized demands.

    The object behaves like the ordinary normalized NumPy array while
    carrying the raw demands, capacity and whether the leading Depot entry is
    included.  Passing it to :func:`normalize_demands` again raises instead of
    dividing by capacity a second time.  ``np.asarray(tagged)`` intentionally
    drops the tag; callers that need the guard should pass the object itself.
    """

    raw_demands: np.ndarray
    capacity: float
    include_depot: bool

    def __new__(
        cls,
        input_array: Any,
        *,
        raw_demands: Any,
        capacity: float,
        include_depot: bool,
    ) -> "NormalizedDemands":
        obj = np.asarray(input_array, dtype=np.float64).view(cls)
        obj.raw_demands = np.array(raw_demands, dtype=np.float64, copy=True)
        obj.capacity = float(capacity)
        obj.include_depot = bool(include_depot)
        return obj

    def __array_finalize__(self, obj: Any) -> None:
        if obj is None:
            return
        self.raw_demands = getattr(obj, "raw_demands", None)
        self.capacity = getattr(obj, "capacity", None)
        self.include_depot = getattr(obj, "include_depot", None)

    @property
    def normalized_demands(self) -> np.ndarray:
        return np.asarray(self, dtype=np.float64)


def _validate_capacity(capacity: Any) -> float:
    try:
        array = np.asarray(capacity)
    except (TypeError, ValueError) as exc:
        raise ValueError("capacity must be a finite positive scalar.") from exc
    if (
        array.ndim != 0
        or not np.issubdtype(array.dtype, np.number)
        or np.issubdtype(array.dtype, np.complexfloating)
        or np.issubdtype(array.dtype, np.bool_)
    ):
        raise ValueError("capacity must be a finite positive scalar.")
    value = float(array)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("capacity must be a finite positive scalar.")
    return value


def _validate_include_depot(include_depot: Any) -> bool:
    if not isinstance(include_depot, (bool, np.bool_)):
        raise ValueError("include_depot must be a boolean.")
    return bool(include_depot)


def normalize_demands(
    demands: Any,
    capacity: Any,
    *,
    include_depot: bool = False,
) -> NormalizedDemands:
    """Return ``demands / capacity`` while preserving raw demand provenance.

    Parameters
    ----------
    demands:
        One-dimensional numeric demand array.  By default it contains only
        customers, i.e. shape ``(num_customers,)``.  With
        ``include_depot=True`` it must have shape ``(num_customers + 1,)``
        and a zero leading Depot entry.
    capacity:
        Finite positive scalar vehicle capacity.
    include_depot:
        Explicitly selects the customer-only or Depot-including convention.
        The two conventions are never inferred from array length alone.

    The function does not clip out-of-range demands: negative, non-finite or
    over-capacity values are rejected.  The returned :class:`NormalizedDemands`
    object keeps a copy of the raw demands and capacity for final feasibility
    checks and refuses another call to :func:`normalize_demands`.
    """
    if isinstance(demands, NormalizedDemands):
        raise ValueError(
            "demands are already normalized; do not normalize the same demands twice."
        )
    include_depot = _validate_include_depot(include_depot)
    cap = _validate_capacity(capacity)

    try:
        array = np.asarray(demands)
    except (TypeError, ValueError) as exc:
        raise ValueError("demands must be a one-dimensional numeric array.") from exc
    if (
        not np.issubdtype(array.dtype, np.number)
        or np.issubdtype(array.dtype, np.complexfloating)
        or np.issubdtype(array.dtype, np.bool_)
    ):
        raise ValueError("demands must be a one-dimensional numeric array.")
    if array.ndim != 1:
        raise ValueError("demands must be a one-dimensional numeric array.")
    if include_depot:
        if array.shape[0] < 2:
            raise ValueError(
                "demands including the depot must have shape (num_customers + 1,)."
            )
    elif array.shape[0] < 1:
        raise ValueError("demands must contain at least one customer.")

    raw = np.array(array, dtype=np.float64, copy=True)
    if not np.isfinite(raw).all():
        raise ValueError("demands must contain only finite values.")
    if include_depot:
        if raw[0] != 0.0:
            raise ValueError(
                "the depot demand must be zero when include_depot=True."
            )
        customer_demands = raw[1:]
    else:
        customer_demands = raw
    if np.any(customer_demands < 0.0):
        raise ValueError("demands must be non-negative.")
    if np.any(customer_demands > cap):
        raise ValueError("each customer demand must not exceed capacity.")

    normalized = raw / cap
    if include_depot:
        # -0.0 is numerically equal to zero; canonicalise the depot slot.
        normalized[0] = 0.0
    return NormalizedDemands(
        normalized,
        raw_demands=raw,
        capacity=cap,
        include_depot=include_depot,
    )


class CVRPInput(dict):
    """Official L2R validation-data tensors plus normalization provenance.

    The mapping has exactly the three keys consumed by
    ``CVRPEnv.load_problems(..., validation_data=...)``.  The extra attributes
    are not mapping entries; they retain the original proxy coordinates, the
    translation/scale, raw customer demands and capacity so callers can
    separately reconstruct geometry and verify the original feasibility.
    """

    def __init__(
        self,
        *,
        depot_xy: Any,
        node_xy: Any,
        node_demand: Any,
        coordinates: np.ndarray,
        normalized_coordinates: np.ndarray,
        xy_offset: np.ndarray,
        xy_scale: float,
        degenerate: bool,
        normalized_demands: NormalizedDemands,
        capacity: float,
        include_depot: bool,
        device: Any,
    ) -> None:
        super().__init__(
            depot_xy=depot_xy,
            node_xy=node_xy,
            node_demand=node_demand,
        )
        self.coordinates = np.array(coordinates, dtype=np.float64, copy=True)
        self.normalized_coordinates = np.array(
            normalized_coordinates, dtype=np.float64, copy=True
        )
        self.xy_offset = np.array(xy_offset, dtype=np.float64, copy=True)
        self.xy_scale = float(xy_scale)
        self.degenerate = bool(degenerate)
        self.normalized_demands = normalized_demands
        self.capacity = float(capacity)
        self.include_depot = bool(include_depot)
        self.device = device

    @property
    def coords(self) -> np.ndarray:
        return self.coordinates

    @property
    def normalized_coords(self) -> np.ndarray:
        return self.normalized_coordinates

    @property
    def raw_demands(self) -> np.ndarray:
        """Raw demands in the same layout as the adapter input."""
        return np.array(self.normalized_demands.raw_demands, dtype=np.float64, copy=True)

    @property
    def customer_demands(self) -> np.ndarray:
        """Raw demands of customers only (Depot excluded)."""
        raw = self.normalized_demands.raw_demands
        return np.array(raw[1:] if self.include_depot else raw, dtype=np.float64, copy=True)

    @property
    def validation_data(self) -> dict[str, Any]:
        """Alias exposing this object as the plain validation_data dict."""
        return self


def prepare_cvrp_input(
    coords: Any,
    demands: Any,
    capacity: Any = None,
    device: Any = "cpu",
    *,
    include_depot: bool | None = None,
) -> CVRPInput:
    """Adapt one CVRP instance to the official L2R ``validation_data`` layout.

    ``coords`` has shape ``(num_customers + 1, 2)`` with the Depot at row 0.
    ``demands`` is either ``(num_customers,)`` raw customer demands
    (``include_depot=False``, the default), ``(num_customers + 1,)`` raw
    demands with a zero Depot entry (``include_depot=True``), or an explicitly
    tagged :class:`NormalizedDemands` produced by :func:`normalize_demands`.
    A tagged object is reused without re-normalization; when supplied,
    ``capacity`` and ``include_depot`` must agree with its metadata.

    Returns a :class:`CVRPInput` mapping with keys ``depot_xy``, ``node_xy``,
    ``node_demand`` as contiguous float32 tensors on ``device`` and shapes
    ``(1, 1, 2)``, ``(1, num_customers, 2)`` and ``(1, num_customers)``.
    The Depot is never included in ``node_demand``.
    """
    import torch

    normalization = normalize_global_coordinates(coords)
    num_nodes = int(normalization.coordinates.shape[0])

    if isinstance(demands, NormalizedDemands):
        if include_depot is not None:
            include_depot = _validate_include_depot(include_depot)
            if include_depot != bool(demands.include_depot):
                raise ValueError(
                    "include_depot does not match the tagged normalized demands."
                )
        else:
            include_depot = bool(demands.include_depot)
        if capacity is not None:
            supplied_capacity = _validate_capacity(capacity)
            if supplied_capacity != float(demands.capacity):
                raise ValueError(
                    "capacity does not match the tagged normalized demands."
                )
        normalized = demands
        raw = np.array(demands.raw_demands, dtype=np.float64, copy=True)
    else:
        if capacity is None:
            raise ValueError("capacity is required when demands are not normalized.")
        include_depot_bool = (
            False if include_depot is None else _validate_include_depot(include_depot)
        )
        normalized = normalize_demands(
            demands,
            capacity,
            include_depot=include_depot_bool,
        )
        include_depot = include_depot_bool
        raw = np.array(normalized.raw_demands, dtype=np.float64, copy=True)

    expected_raw_length = num_nodes if include_depot else num_nodes - 1
    if raw.shape != (expected_raw_length,):
        convention = "including" if include_depot else "excluding"
        raise ValueError(
            f"demands ({convention} the depot) must have shape "
            f"({expected_raw_length},) for coords with {num_nodes} nodes, "
            f"got {raw.shape}."
        )

    normalized_array = np.asarray(normalized, dtype=np.float64)
    if include_depot:
        normalized_customers = normalized_array[1:]
    else:
        normalized_customers = normalized_array

    try:
        torch_device = torch.device(device)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid device: {device!r}") from exc
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("device requests CUDA, but CUDA is not available.")

    depot_xy = torch.from_numpy(
        np.ascontiguousarray(
            normalization.normalized_coordinates[:1], dtype=np.float32
        )
    ).unsqueeze(0).to(torch_device)
    node_xy = torch.from_numpy(
        np.ascontiguousarray(
            normalization.normalized_coordinates[1:], dtype=np.float32
        )
    ).unsqueeze(0).to(torch_device)
    node_demand = torch.from_numpy(
        np.ascontiguousarray(normalized_customers, dtype=np.float32)
    ).unsqueeze(0).to(torch_device)

    # Keep the raw customer demands available for final feasibility checks.
    # Store them on the tagged object as well so the adapter's provenance is
    # inspectable without touching the original optimization cost.
    result = CVRPInput(
        depot_xy=depot_xy,
        node_xy=node_xy,
        node_demand=node_demand,
        coordinates=normalization.coordinates,
        normalized_coordinates=normalization.normalized_coordinates,
        xy_offset=normalization.offset,
        xy_scale=normalization.scale,
        degenerate=normalization.degenerate,
        normalized_demands=normalized,
        capacity=float(normalized.capacity),
        include_depot=include_depot,
        device=torch_device,
    )
    # ``normalized_demands`` retains raw demands including depot when
    # include_depot=True; expose customer-only raw values through the
    # documented property.  The array intentionally stays in input layout.
    return result
