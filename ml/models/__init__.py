"""
Tiny Object Detection Models and Feature Preservation Modules.
"""
from ml.models.spd_conv import SpaceToDepth, SPDConv, replace_stride2_conv_with_spd
from ml.models.feature_fusion import AdaptiveFeatureFusion, WeightedBiFPNFusion, build_fusion
from ml.models.scale_aware_loss import ScaleAwareBboxLoss, build_scale_aware_detection_loss
from ml.models.research_model import ResearchDetector, build_research_model
from ml.models.yolov8_p2 import build_p2_model, P2BackboneFeatureExtractor, DETECT_LAYER_IDX, P3_NECK_LAYER_IDX
from ml.models.yolov8_ste import YOLOv8STEDetector, soft_nms, EMA

__all__ = [
    "SpaceToDepth",
    "SPDConv",
    "replace_stride2_conv_with_spd",
    "AdaptiveFeatureFusion",
    "WeightedBiFPNFusion",
    "build_fusion",
    "ScaleAwareBboxLoss",
    "build_scale_aware_detection_loss",
    "ResearchDetector",
    "build_research_model",
    "build_p2_model",
    "P2BackboneFeatureExtractor",
    "DETECT_LAYER_IDX",
    "P3_NECK_LAYER_IDX",
    "YOLOv8STEDetector",
    "soft_nms",
    "EMA",
]
