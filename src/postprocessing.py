"""
Post-processing: merge overlapping detections, filter by duration.

Non-Maximum Suppression (NMS) for audio — the same concept used in
object detection, applied to overlapping time intervals.
"""

import numpy as np
from typing import List, Dict, Tuple
from src.utils import get_logger

logger = get_logger(__name__)


def merge_overlapping_events(timestamps: np.ndarray, scores: np.ndarray,
                              merge_gap_sec: float = 0.15
                              ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Merge windows that are close together into single events.
    Uses NMS with confidence-weighted merging.
    """
    if len(timestamps) == 0:
        return np.array([]).reshape(0, 2), np.array([])

    # Sort by start time
    order = np.argsort(timestamps[:, 0])
    timestamps = timestamps[order]
    scores = scores[order]

    merged_ts = []
    merged_scores = []
    current_start, current_end = timestamps[0]
    current_scores = [scores[0]]

    for i in range(1, len(timestamps)):
        start, end = timestamps[i]
        # Merge if gap to current event is small enough
        if start <= current_end + merge_gap_sec:
            current_end = max(current_end, end)
            current_scores.append(scores[i])
        else:
            merged_ts.append([current_start, current_end])
            merged_scores.append(float(np.max(current_scores)))  # max confidence
            current_start, current_end = start, end
            current_scores = [scores[i]]

    merged_ts.append([current_start, current_end])
    merged_scores.append(float(np.max(current_scores)))

    logger.info(f"NMS: {len(timestamps)} windows → {len(merged_ts)} events")
    return np.array(merged_ts), np.array(merged_scores)


def filter_by_duration(timestamps: np.ndarray, scores: np.ndarray,
                        min_dur: float, max_dur: float
                        ) -> Tuple[np.ndarray, np.ndarray]:
    """Remove detections that are too short or too long to be real events."""
    if len(timestamps) == 0:
        return timestamps, scores
    durations = timestamps[:, 1] - timestamps[:, 0]
    mask = (durations >= min_dur) & (durations <= max_dur)
    logger.info(f"Duration filter: {mask.sum()}/{len(mask)} events kept "
                f"({min_dur:.2f}s–{max_dur:.2f}s)")
    return timestamps[mask], scores[mask]


def postprocess(timestamps: np.ndarray, scores: np.ndarray,
                config: dict) -> List[Dict]:
    """Full post-processing pipeline → final JSON-ready event list."""
    cfg = config["detection"]

    # Step 1: Merge overlapping
    timestamps, scores = merge_overlapping_events(
        timestamps, scores, merge_gap_sec=cfg["merge_gap_sec"]
    )

    # Step 2: Filter by duration
    timestamps, scores = filter_by_duration(
        timestamps, scores,
        min_dur=cfg["min_event_duration_sec"],
        max_dur=cfg["max_event_duration_sec"],
    )

    # Step 3: Build output
    events = []
    for (start, end), score in zip(timestamps, scores):
        events.append({
            "start": round(float(start), 3),
            "end": round(float(end), 3),
            "duration": round(float(end - start), 3),
            "confidence": round(float(score), 4),
        })

    events.sort(key=lambda x: x["start"])
    logger.info(f"Final events detected: {len(events)}")
    return events