"""Primary classical 3D point cloud registration algorithm (Member 2):
Scale-Adaptive Multi-Start Reciprocal Robust Generalized-ICP on SE(3).
"""
from .robust_gicp import Method, RobustGICPRegistrator

GICPRegistrator = RobustGICPRegistrator

__all__ = ["Method", "RobustGICPRegistrator", "GICPRegistrator"]
