"""Alias of lc2rerun.geometry under the task-plan name 'gt' (SE3 helpers, T_ab convention, query_world,
KITTI rectification, SLAM interpolation with the slerp gap rule, LiDAR-to-pose clock).

No logic lives here: api.GATE_DEPS binds the gates to geometry.py, so every GT computation must stay in that file.
"""
from .geometry import *  # noqa: F401,F403
from .geometry import (LEGACY_CENTRE_KEYS, boreas_dep_pose, centre, clock_offset_const, db_side_pose,  # noqa: F401
                       fit_linear_clock, gt_for, gt_relative, interp_pose, interp_poses, inv_se3, is_pose,
                       kf_dist, kitti_cam_pose, legacy_invert_allowed, load_tum_poses, mounting_vertical,
                       nearest_pose, plausible, pose_clock, pose_errors, pose_ok, query_world, rot_err_deg, rt_of,
                       se3, side_pose, vivid_cam_pose)
