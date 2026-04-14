import os
from dataclasses import dataclass, field
from typing import Any, List, Optional

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import supervision as sv
import torch

# unchanged from main
torch.use_deterministic_algorithms(False)

from autodistill.detection import CaptionOntology, DetectionBaseModel
from autodistill.helpers import load_image
from groundingdino.util.inference import Model
from segment_anything import SamPredictor

from autodistill_grounded_sam.helpers import (
    combine_detections,
    load_grounding_dino,
    load_SAM,
    suppress_by_negative_boxes,
)

HOME = os.path.expanduser("~")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class GroundedSAM(DetectionBaseModel):
    """Grounding DINO + SAM base model with optional negative-prompt suppression.

    When ``negative_prompts`` is set, detections whose bbox IoU with any
    negative-prompt detection is at least ``negative_iou_threshold`` are
    dropped at label time. This trades a modest amount of recall for a
    substantial gain in precision on visually confusable classes.

    Args:
        ontology: Positive class ontology, as in the base library.
        box_threshold: GroundingDINO box-confidence threshold.
        text_threshold: GroundingDINO text-confidence threshold.
        negative_prompts: Optional list of natural-language prompts whose
            detections suppress overlapping positives at label time. Runs
            in a single batched ``predict_with_classes`` call.
        negative_iou_threshold: IoU threshold (in [0, 1]) above which a
            positive detection is suppressed by an overlapping negative.
            Higher values are more conservative (suppress less).
    """

    ontology: CaptionOntology
    grounding_dino_model: Model = field(init=False)
    sam_predictor: SamPredictor = field(init=False)
    box_threshold: float = 0.35
    text_threshold: float = 0.25
    negative_prompts: Optional[List[str]] = None
    negative_iou_threshold: float = 0.5

    def __post_init__(self):
        if not 0.0 <= self.negative_iou_threshold <= 1.0:
            raise ValueError(
                f"negative_iou_threshold must be in [0, 1], got "
                f"{self.negative_iou_threshold}"
            )
        self.grounding_dino_model = load_grounding_dino()
        self.sam_predictor = load_SAM()

    def predict(self, input: Any) -> sv.Detections:
        """Run GroundingDINO + SAM with optional negative-prompt suppression."""
        image = load_image(input, return_format="cv2")

        # Positive prompts (existing behavior)
        detections_list = []
        for description in self.ontology.prompts():
            detections = self.grounding_dino_model.predict_with_classes(
                image=image,
                classes=[description],
                box_threshold=self.box_threshold,
                text_threshold=self.text_threshold,
            )
            detections_list.append(detections)
        detections = combine_detections(
            detections_list, overwrite_class_ids=range(len(detections_list))
        )

        # Negative-prompt suppression (new behavior; opt-in)
        if self.negative_prompts:
            # One forward pass per negative prompt. GroundingDINO's
            # predict_with_classes concatenates classes into one caption and
            # does substring matching back to class IDs; combining prompts
            # materially degrades recall (validated empirically — see
            # benchmarks/validate_batched_vs_per_prompt.py). Expect ~1.4x
            # per-image latency per negative prompt.
            negative_boxes = []
            for prompt in self.negative_prompts:
                neg = self.grounding_dino_model.predict_with_classes(
                    image=image,
                    classes=[prompt],
                    box_threshold=self.box_threshold,
                    text_threshold=self.text_threshold,
                )
                if len(neg.xyxy):
                    negative_boxes.append(neg.xyxy)
            negative_xyxy = (
                np.concatenate(negative_boxes, axis=0)
                if negative_boxes
                else np.empty((0, 4))
            )
            # Class IDs from negative detections are intentionally discarded;
            # only bboxes are used for suppression.
            detections = suppress_by_negative_boxes(
                detections,
                negative_xyxy,
                self.negative_iou_threshold,
            )

        # SAM (unchanged from main)
        xyxy = detections.xyxy
        self.sam_predictor.set_image(image)
        result_masks = []
        for box in xyxy:
            masks, scores, logits = self.sam_predictor.predict(
                box=box, multimask_output=False
            )
            index = np.argmax(scores)
            result_masks.append(masks[index])

        detections.mask = np.array(result_masks)

        # separate in supervision to combine detections and override class_ids
        return detections
