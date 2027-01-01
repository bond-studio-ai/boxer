# Copyright (c) Meta Platforms, Inc. and affiliates.
# This source code is licensed under the CC-BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Per-frame identity decisions, independent of matching and box fusion."""

from dataclasses import dataclass
from enum import Enum

from utils.tw.obb import ObbTW


class TrackState(Enum):
    TENTATIVE = 0  # New, not yet confirmed
    ACTIVE = 1  # Confirmed track
    INACTIVE = 2  # Lost (not matched for some frames)


@dataclass
class TrackedInstance:
    """A tracked 3D object instance."""

    obb: ObbTW  # Current fused OBB
    track_id: int  # Unique monotonic ID
    support_count: int  # Total matched detections
    last_seen_frame: int  # Last frame index where matched
    first_seen_frame: int  # First frame index where created
    state: TrackState  # Current track state
    accumulated_weight: float  # Running sum of confidence weights
    missed_count: int = 0  # Frames where visible but unmatched
    last_visible: bool = True  # Whether track was visible in last aging check
    cached_text: str = "?"  # Cached text label (updated on match)

    @property
    def confirmed(self) -> bool:
        """A short occlusion preserves both output eligibility and merge eligibility."""
        return self.state in (TrackState.ACTIVE, TrackState.INACTIVE)

    def matched(self, frame: int, *, min_hits: int, min_confidence_mass: float) -> None:
        self.support_count += 1
        self.last_seen_frame = frame
        self.missed_count = 0
        self.last_visible = True
        # Preserve the tracker calibration. Hits include this detection, while
        # confidence is the mass from prior frames, before the new box is fused.
        if (
            self.confirmed
            or self.support_count >= min_hits
            or self.accumulated_weight >= min_confidence_mass
        ):
            self.state = TrackState.ACTIVE

    def unmatched(self, frame: int, *, visible: bool) -> None:
        if self.state is TrackState.ACTIVE and frame > self.last_seen_frame:
            self.state = TrackState.INACTIVE
        self.last_visible = visible
        if visible:
            self.missed_count += 1

    def retirement_reason(self, frame: int, max_missed: int) -> str | None:
        avg_prob = self.accumulated_weight / max(self.support_count, 1)
        limit = int(max_missed * (0.5 + avg_prob))
        if self.missed_count >= limit:
            return (
                f"missed={self.missed_count}/{limit} "
                f"avg_prob={avg_prob:.3f} support={self.support_count}"
            )
        gap = frame - self.last_seen_frame
        if self.state is TrackState.TENTATIVE and gap >= 2:
            return f"TENTATIVE missed {gap} frames"
        return None
