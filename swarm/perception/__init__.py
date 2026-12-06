"""Perception: ONNX detector, geotag projection, per-scout look tracker, calibrated confidence,
and the measured detector model for no-frame runs. See each module's docstring.

T-PER-1: nothing in this package imports the simulator (swarm.sim); see swarm/tests/test_perception_isolation.py.
"""
from swarm.perception.calibration import (LookEvidence, UncalibratedConfidence, fit_confidence_model,
                                          load_model, save_model)
from swarm.perception.detector import DetectorConfig, OnnxDetector, box_anchor
from swarm.perception.geotag import (FlatGround, GeotagNoise, HeightMapGround, camera_matrix, geotag_covariance,
                                     geotag_frame_pixels, ground_to_pixel, pixel_to_ground)
from swarm.perception.tracker import LookTracker

__all__ = ["LookEvidence", "UncalibratedConfidence", "fit_confidence_model", "load_model", "save_model",
           "DetectorConfig", "OnnxDetector", "box_anchor", "FlatGround", "GeotagNoise", "HeightMapGround",
           "camera_matrix", "geotag_covariance", "geotag_frame_pixels", "ground_to_pixel", "pixel_to_ground",
           "LookTracker"]
