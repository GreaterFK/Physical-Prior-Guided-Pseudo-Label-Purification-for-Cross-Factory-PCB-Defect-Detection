"""Physical-Prior-Guided Self-Training (PPG-ST) core package."""

from .physics_priors import (
    extract_image_physics_maps,
    extract_box_physics_features,
    screen_candidate_box,
    filter_image_candidates,
)
from .eval_metrics import (
    box_iou_matrix,
    compute_p1_p2_ap,
    compute_contamination_stats,
)

__all__ = [
    "extract_image_physics_maps",
    "extract_box_physics_features",
    "screen_candidate_box",
    "filter_image_candidates",
    "box_iou_matrix",
    "compute_p1_p2_ap",
    "compute_contamination_stats",
]
