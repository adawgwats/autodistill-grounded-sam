"""Tests for negative_prompts suppression in GroundedSAM.

Monkeypatches model loaders so no GroundingDINO or SAM weights are downloaded.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import supervision as sv
from autodistill.detection import CaptionOntology

from autodistill_grounded_sam.helpers import suppress_by_negative_boxes


def _det(xyxy):
    arr = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
    return sv.Detections(
        xyxy=arr,
        confidence=np.ones(len(arr), dtype=np.float32),
        class_id=np.zeros(len(arr), dtype=np.int64),
    )


def _make_sam_mock():
    mock = MagicMock()
    mock.predict.return_value = (
        np.zeros((1, 32, 32), dtype=bool),
        np.array([0.9]),
        None,
    )
    return mock


# Unit tests for the helper (no model needed)


def test_suppress_by_negative_boxes_no_negatives():
    pos = _det([[0, 0, 10, 10]])
    out = suppress_by_negative_boxes(pos, np.empty((0, 4)), 0.5)
    assert len(out.xyxy) == 1


def test_suppress_by_negative_boxes_no_positives():
    pos = _det(np.empty((0, 4)))
    out = suppress_by_negative_boxes(pos, np.array([[0, 0, 10, 10]]), 0.5)
    assert len(out.xyxy) == 0


def test_suppress_by_negative_boxes_full_overlap_suppresses():
    pos = _det([[0, 0, 10, 10]])
    out = suppress_by_negative_boxes(pos, np.array([[0, 0, 10, 10]]), 0.5)
    assert len(out.xyxy) == 0


def test_suppress_by_negative_boxes_disjoint_keeps():
    pos = _det([[0, 0, 10, 10]])
    out = suppress_by_negative_boxes(pos, np.array([[100, 100, 110, 110]]), 0.5)
    assert len(out.xyxy) == 1


def test_suppress_by_negative_boxes_threshold_boundary():
    # IoU([0,0,10,10], [3,0,10,10]) = inter 70 / union 100 = 0.7
    pos = _det([[0, 0, 10, 10]])
    high_overlap = np.array([[3, 0, 10, 10]])
    assert len(suppress_by_negative_boxes(pos, high_overlap, 0.5).xyxy) == 0
    assert len(suppress_by_negative_boxes(pos, high_overlap, 0.8).xyxy) == 1


# Integration tests (loaders mocked)


@patch("autodistill_grounded_sam.grounded_sam.load_SAM")
@patch("autodistill_grounded_sam.grounded_sam.load_grounding_dino")
def test_negative_prompts_none_preserves_behavior(mock_dino, mock_sam):
    from autodistill_grounded_sam.grounded_sam import GroundedSAM

    mock_dino.return_value.predict_with_classes.return_value = _det([[10, 10, 20, 20]])
    mock_sam.return_value = _make_sam_mock()

    model = GroundedSAM(ontology=CaptionOntology({"thing": "thing"}))
    out = model.predict(np.zeros((32, 32, 3), dtype=np.uint8))
    assert len(out.xyxy) == 1


@patch("autodistill_grounded_sam.grounded_sam.load_SAM")
@patch("autodistill_grounded_sam.grounded_sam.load_grounding_dino")
def test_negative_prompts_empty_list_equals_none(mock_dino, mock_sam):
    """Passing [] should be equivalent to passing None — no suppression pass."""
    from autodistill_grounded_sam.grounded_sam import GroundedSAM

    mock_dino.return_value.predict_with_classes.return_value = _det([[10, 10, 20, 20]])
    mock_sam.return_value = _make_sam_mock()

    model = GroundedSAM(
        ontology=CaptionOntology({"thing": "thing"}),
        negative_prompts=[],
    )
    out = model.predict(np.zeros((32, 32, 3), dtype=np.uint8))
    assert len(out.xyxy) == 1
    # Only the positive pass should have called predict_with_classes
    assert mock_dino.return_value.predict_with_classes.call_count == 1


@patch("autodistill_grounded_sam.grounded_sam.load_SAM")
@patch("autodistill_grounded_sam.grounded_sam.load_grounding_dino")
def test_negative_prompts_suppresses_overlapping(mock_dino, mock_sam):
    from autodistill_grounded_sam.grounded_sam import GroundedSAM

    # Positive: bottle at [10,10,20,20]; Negative (batched): ball at same location
    mock_dino.return_value.predict_with_classes.side_effect = [
        _det([[10, 10, 20, 20]]),
        _det([[10, 10, 20, 20]]),
    ]
    mock_sam.return_value = _make_sam_mock()

    model = GroundedSAM(
        ontology=CaptionOntology({"bottle": "bottle"}),
        negative_prompts=["ball"],
    )
    out = model.predict(np.zeros((32, 32, 3), dtype=np.uint8))
    assert len(out.xyxy) == 0


@patch("autodistill_grounded_sam.grounded_sam.load_SAM")
@patch("autodistill_grounded_sam.grounded_sam.load_grounding_dino")
def test_negative_prompts_no_overlap_keeps_all(mock_dino, mock_sam):
    from autodistill_grounded_sam.grounded_sam import GroundedSAM

    mock_dino.return_value.predict_with_classes.side_effect = [
        _det([[10, 10, 20, 20]]),  # positive
        _det([[100, 100, 110, 110]]),  # negative — disjoint
    ]
    mock_sam.return_value = _make_sam_mock()

    model = GroundedSAM(
        ontology=CaptionOntology({"bottle": "bottle"}),
        negative_prompts=["ball"],
    )
    out = model.predict(np.zeros((128, 128, 3), dtype=np.uint8))
    assert len(out.xyxy) == 1


@patch("autodistill_grounded_sam.grounded_sam.load_SAM")
@patch("autodistill_grounded_sam.grounded_sam.load_grounding_dino")
def test_negative_prompts_no_positives_returns_empty(mock_dino, mock_sam):
    from autodistill_grounded_sam.grounded_sam import GroundedSAM

    mock_dino.return_value.predict_with_classes.side_effect = [
        _det(np.empty((0, 4))),  # positive: nothing
        _det([[10, 10, 20, 20]]),  # negative: something
    ]
    mock_sam.return_value = _make_sam_mock()

    model = GroundedSAM(
        ontology=CaptionOntology({"bottle": "bottle"}),
        negative_prompts=["ball"],
    )
    out = model.predict(np.zeros((32, 32, 3), dtype=np.uint8))
    assert len(out.xyxy) == 0


@patch("autodistill_grounded_sam.grounded_sam.load_SAM")
@patch("autodistill_grounded_sam.grounded_sam.load_grounding_dino")
def test_negative_prompts_all_suppressed_returns_empty(mock_dino, mock_sam):
    from autodistill_grounded_sam.grounded_sam import GroundedSAM

    mock_dino.return_value.predict_with_classes.side_effect = [
        _det([[10, 10, 20, 20], [30, 30, 40, 40]]),  # positives
        _det([[10, 10, 20, 20], [30, 30, 40, 40]]),  # negatives — both overlap
    ]
    mock_sam.return_value = _make_sam_mock()

    model = GroundedSAM(
        ontology=CaptionOntology({"bottle": "bottle"}),
        negative_prompts=["ball"],
    )
    out = model.predict(np.zeros((64, 64, 3), dtype=np.uint8))
    assert len(out.xyxy) == 0


@patch("autodistill_grounded_sam.grounded_sam.load_SAM")
@patch("autodistill_grounded_sam.grounded_sam.load_grounding_dino")
def test_negative_iou_threshold_boundary_at_0_49_and_0_51(mock_dino, mock_sam):
    """At IoU 0.5, threshold 0.49 suppresses; threshold 0.51 keeps."""
    from autodistill_grounded_sam.grounded_sam import GroundedSAM

    # IoU([0,0,10,10] (area 100), [0,0,10,5] (area 50)) = inter 50 / union 100 = 0.5
    pos_xyxy = [[0, 0, 10, 10]]
    neg_xyxy = [[0, 0, 10, 5]]
    mock_sam.return_value = _make_sam_mock()

    # threshold 0.51 — IoU 0.5 < 0.51, kept
    mock_dino.return_value.predict_with_classes.side_effect = [
        _det(pos_xyxy),
        _det(neg_xyxy),
    ]
    model = GroundedSAM(
        ontology=CaptionOntology({"bottle": "bottle"}),
        negative_prompts=["ball"],
        negative_iou_threshold=0.51,
    )
    out = model.predict(np.zeros((32, 32, 3), dtype=np.uint8))
    assert len(out.xyxy) == 1

    # threshold 0.49 — IoU 0.5 >= 0.49, suppressed
    mock_dino.return_value.predict_with_classes.side_effect = [
        _det(pos_xyxy),
        _det(neg_xyxy),
    ]
    model = GroundedSAM(
        ontology=CaptionOntology({"bottle": "bottle"}),
        negative_prompts=["ball"],
        negative_iou_threshold=0.49,
    )
    out = model.predict(np.zeros((32, 32, 3), dtype=np.uint8))
    assert len(out.xyxy) == 0


@patch("autodistill_grounded_sam.grounded_sam.load_SAM")
@patch("autodistill_grounded_sam.grounded_sam.load_grounding_dino")
def test_negative_prompts_runs_one_call_per_prompt(mock_dino, mock_sam):
    """With N negative prompts, GroundingDINO is called 1 + N times.

    Batched (classes=[all_negatives]) was tried but empirically lost detections
    due to phrase-to-class substring matching — see
    benchmarks/validate_batched_vs_per_prompt.py. This test pins the
    per-prompt contract so a future batching optimization must prove
    equivalence before it lands.
    """
    from autodistill_grounded_sam.grounded_sam import GroundedSAM

    # 1 positive pass + 3 negative passes = 4 calls
    mock_dino.return_value.predict_with_classes.side_effect = [
        _det([[10, 10, 20, 20]]),  # positive: bottle
        _det([[100, 100, 110, 110]]),  # negative pass 1: ball (disjoint)
        _det([[200, 200, 210, 210]]),  # negative pass 2: toy (disjoint)
        _det([[300, 300, 310, 310]]),  # negative pass 3: pinecone (disjoint)
    ]
    mock_sam.return_value = _make_sam_mock()

    model = GroundedSAM(
        ontology=CaptionOntology({"bottle": "bottle"}),
        negative_prompts=["ball", "toy", "pinecone"],
    )
    out = model.predict(np.zeros((512, 512, 3), dtype=np.uint8))
    assert len(out.xyxy) == 1
    assert mock_dino.return_value.predict_with_classes.call_count == 4


def test_negative_iou_threshold_validation_rejects_out_of_range():
    with patch("autodistill_grounded_sam.grounded_sam.load_grounding_dino"), patch(
        "autodistill_grounded_sam.grounded_sam.load_SAM"
    ):
        from autodistill_grounded_sam.grounded_sam import GroundedSAM

        with pytest.raises(ValueError, match="negative_iou_threshold"):
            GroundedSAM(
                ontology=CaptionOntology({"x": "x"}),
                negative_iou_threshold=1.5,
            )
