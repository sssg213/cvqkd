"""Continuous frequency-only resampling using the original cubic-spline rule.

The spline is constructed once for the complete, read-only input recording with
``scipy.interpolate.make_interp_spline(k=3)``. This is the same not-a-knot cubic
spline used by ``interp1d(kind="cubic")``, rather than a local four-point
Lagrange polynomial. Subsequent blocks only evaluate this spline at continuous
input coordinates. Sampling-phase compensation remains in the Godard FFT path.

Arrays are channel first, ``(channels, samples)``; a one-dimensional input is
viewed as one channel. All channels share the same input coordinates. The
lookahead setting describes the logical input window available for producing a
fixed-size output block; it does not refit the spline or alter its coefficients.
Consequently one-and-a-half-block and two-block lookahead give identical values.
This offline implementation retains the complete input and the spline
coefficients; it is not a bounded-memory online spline fitter.

Construction temporarily needs a float64 coordinate vector (8 bytes per input
sample), in addition to the spline knot vector and coefficient storage. The
coordinate vector is not retained as a separate attribute. ``construction_info``
reports the arrays retained by this object; SciPy's temporary fitting workspace
can make peak memory higher. No additional full copy of the raw input is made
by this module.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.interpolate import BSpline, make_interp_spline


def _channel_first(data: np.ndarray) -> np.ndarray:
    """Return a read-only view without changing the caller's array flags."""
    array = np.asarray(data)
    if array.ndim == 1:
        array = array[np.newaxis, :]
    if array.ndim != 2:
        raise ValueError("data must have shape (samples,) or (channels, samples)")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError("data must contain real or complex numbers")
    if array.shape[1] < 4:
        raise ValueError("cubic-spline construction requires at least four samples")
    result = array.view()
    result.flags.writeable = False
    return result


class StreamingSplineResampler:
    """Evaluate consecutive blocks without resetting the global input position.

    ``pull(epsilon)`` generates at most ``block_size`` output samples, using the
    input-coordinate step ``1 / (1 - epsilon)``. Frequency is dimensionless
    (multiply by 1e6 for ppm). A change in epsilon changes subsequent spacing
    while preserving the next unread coordinate. There is deliberately no
    phase-offset argument: the original frequency-domain fractional-delay
    compensation is performed by the Godard processing block.

    ``sample(positions)`` evaluates additional valid coordinates without changing
    the read position or block audit. It can provide preceding/following samples
    needed by the FFT path. Neither method extrapolates, pads, or wraps the data.
    A final ``pull`` can be short; the caller decides whether to keep that tail.

    ``reset`` reuses the already constructed coefficients. It clears only the
    position, logical lookahead window, and small per-block audit dictionaries.
    Input must not be mutated externally after construction, because the spline
    coefficients represent its values at construction time.

    ``check_finite=False`` avoids a separate full-array finite-value scan during
    construction. Use True if the input has not already been validated. All
    requested output positions and frequency control values are always checked.
    """

    def __init__(
        self,
        data: np.ndarray,
        block_size: int = 640,
        lookahead_blocks: float = 2,
        initial_position: float = 0.0,
        *,
        check_finite: bool = False,
    ) -> None:
        if isinstance(block_size, bool) or int(block_size) != block_size or block_size < 1:
            raise ValueError("block_size must be a positive integer")
        if not np.isfinite(lookahead_blocks) or lookahead_blocks < 1:
            raise ValueError("lookahead_blocks must be finite and at least one")
        self._data = _channel_first(data)
        self.block_size = int(block_size)
        self.lookahead_blocks = float(lookahead_blocks)
        self._validate_initial_position(initial_position)

        coordinates = np.arange(self._data.shape[1], dtype=np.float64)
        self._spline = make_interp_spline(
            coordinates,
            self._data,
            k=3,
            axis=1,
            check_finite=check_finite,
        )
        self.construction_info = {
            "input_samples": self._data.shape[1],
            "channels": self._data.shape[0],
            "input_bytes_referenced": self._data.nbytes,
            "temporary_coordinate_bytes": coordinates.nbytes,
            "retained_knot_bytes": self._spline.t.nbytes,
            "retained_coefficient_bytes": self._spline.c.nbytes,
            "check_finite": bool(check_finite),
            "spline_degree": 3,
            "boundary_condition": "not-a-knot",
        }
        self.reset(initial_position)

    def _validate_initial_position(self, initial_position: float) -> None:
        if (
            not np.isfinite(initial_position)
            or initial_position < 0
            or initial_position > self._data.shape[1] - 1
        ):
            raise ValueError("initial_position must be in the input interval [0, N-1]")

    def reset(self, initial_position: float = 0.0) -> None:
        """Restart read state and audit, retaining the existing spline fit."""
        self._validate_initial_position(initial_position)
        self.position = float(initial_position)
        self._last_ratio = 1.0
        self._available_start = 0
        self._available_end = 0
        self.audit: list[dict[str, Any]] = []

    @property
    def exhausted(self) -> bool:
        """Whether the next read coordinate lies beyond the recording."""
        return self.position > self._data.shape[1] - 1

    @property
    def last_audit(self) -> dict[str, Any] | None:
        return self.audit[-1] if self.audit else None

    def sample(self, positions: np.ndarray) -> np.ndarray:
        """Evaluate valid input coordinates without advancing any read state."""
        position = np.asarray(positions, dtype=np.float64)
        if position.ndim != 1:
            raise ValueError("positions must be a one-dimensional array")
        if not np.all(np.isfinite(position)):
            raise ValueError("positions must be finite")
        if np.any(position < 0) or np.any(position > self._data.shape[1] - 1):
            raise ValueError("positions must be in the input interval [0, N-1]")
        if not position.size:
            return np.empty(
                (self._data.shape[0], 0),
                dtype=np.result_type(self._data.dtype, np.float64),
            )
        # BSpline evaluation starts its interval search near the beginning of
        # the supplied knots. Giving it the complete recording on every block
        # needlessly scans the preceding millions of knots. Locate the active
        # spans by binary search and evaluate a view of the existing fit. No
        # coefficients are recomputed, so the result is the original spline.
        degree = self._spline.k
        knots = self._spline.t
        coefficients = self._spline.c
        coefficient_count = len(knots) - degree - 1
        span_first, span_last = np.searchsorted(
            knots,
            [float(np.min(position)), float(np.max(position))],
            side="right",
        ) - 1
        span_first = max(degree, min(int(span_first), coefficient_count - 1))
        span_last = max(degree, min(int(span_last), coefficient_count - 1))
        first = span_first - degree
        end = span_last + 1
        local_spline = BSpline.construct_fast(
            knots[first : end + degree + 1],
            coefficients[first:end],
            degree,
            extrapolate=False,
            axis=self._spline.axis,
        )
        return local_spline(position, extrapolate=False)

    def pull(self, relative_frequency: float) -> tuple[np.ndarray, np.ndarray]:
        """Return the next fixed-output block using frequency correction only."""
        epsilon = float(relative_frequency)
        if not np.isfinite(epsilon) or epsilon >= 1:
            raise ValueError("relative_frequency must be finite and less than 1")
        ratio = 1.0 / (1.0 - epsilon)
        if not np.isfinite(ratio) or ratio <= 0:
            raise ValueError("relative_frequency must produce a finite positive step")
        start_position = self.position
        positions = start_position + ratio * np.arange(self.block_size, dtype=np.float64)
        if not np.all(np.isfinite(positions)):
            raise ValueError("relative_frequency produces non-finite input positions")
        positions = positions[positions <= self._data.shape[1] - 1]
        output_count = positions.size
        before_index = math.floor(start_position)
        self._last_ratio = ratio

        if output_count:
            # Logical prefetch audit only. Coefficients were fitted globally once.
            # Extend the window when a block consumes more than the initial read.
            first_neighbour = max(0, math.floor(float(positions[0])) - 2)
            required_end = min(self._data.shape[1], math.ceil(float(positions[-1])) + 3)
            prefetch = math.ceil(self.lookahead_blocks * self.block_size) + 4
            self._available_start = first_neighbour
            self._available_end = max(
                self._available_end,
                min(self._data.shape[1], max(required_end, first_neighbour + prefetch)),
            )
            values = self.sample(positions)
            self.position = start_position + ratio * output_count
        else:
            values = np.empty(
                (self._data.shape[0], 0),
                dtype=np.result_type(self._data.dtype, np.float64),
            )

        after_index = math.floor(self.position)
        sample_count = self._data.shape[1]
        consumed = max(0, min(sample_count, after_index) - min(sample_count, before_index))
        self.audit.append(
            {
                "block": len(self.audit),
                "relative_frequency": epsilon,
                "ratio": ratio,
                "base_first": start_position,
                "base_next_position": self.position,
                "phase_offset_samples": 0.0,
                "phase_input_offset_samples": 0.0,
                "available_start": self._available_start,
                "available_end": self._available_end,
                "source_window_start": self._available_start,
                "source_window_end": self._available_end,
                "first": float(positions[0]) if output_count else None,
                "last": float(positions[-1]) if output_count else None,
                "next_position": self.position,
                "input_index_start": before_index,
                "input_index": after_index,
                "consumed": consumed,
                "input_consumed": consumed,
                "output_count": int(output_count),
                "partial": bool(output_count < self.block_size),
                "exhausted": self.exhausted,
            }
        )
        return values, positions
