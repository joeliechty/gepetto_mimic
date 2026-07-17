import pyrealsense2 as rs
import numpy as np
from ultralytics import YOLO

class HandTracker:
    def __init__(self, model_path, world_to_cam_tf=None, camera_width=640, camera_height=480, fps=30):
        """
        Initializes the HandTracker with a Realsense camera and a YOLO pose model.
        
        Args:
            model_path (str): Path to the YOLOv11 hand pose model weights (21 keypoints).
            world_to_cam_tf (np.ndarray): 4x4 homogeneous transformation matrix from World to Camera frame.
        """
        self.world_to_cam_tf = world_to_cam_tf if world_to_cam_tf is not None else np.eye(4)
        
        # Invert to get camera-to-world mapping
        self.cam_to_world_tf = np.linalg.inv(self.world_to_cam_tf)
            
        # Initialize YOLO
        self.model = YOLO(model_path)
        
        # Initialize Realsense pipeline
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.config.enable_stream(rs.stream.depth, camera_width, camera_height, rs.format.z16, fps)
        self.config.enable_stream(rs.stream.color, camera_width, camera_height, rs.format.bgr8, fps)
        
        self.profile = self.pipeline.start(self.config)
        
        # Create hardware alignment object to map depth natively onto RGB
        self.align = rs.align(rs.stream.color)
        
        # Extract intrinsic camera parameters for 3D projection
        color_stream = self.profile.get_stream(rs.stream.color)
        self.intrinsics = color_stream.as_video_stream_profile().get_intrinsics()
        
        # Track state
        self.current_keypoints_3d = None 
        
    def stop(self):
        """Stops the Realsense pipeline safely."""
        self.pipeline.stop()
        
    def step(self):
        """Grabs a frame, runs inference, and updates the 3D keypoints array."""
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)
        
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()
        
        if not depth_frame or not color_frame:
            return False
            
        color_image = np.asanyarray(color_frame.get_data())
        
        # Run YOLO inference
        results = self.model(color_image, verbose=False)
        self.current_keypoints_3d = None
        
        # Extract keypoints (assuming at least one hand is detected)
        if len(results) > 0 and results[0].keypoints is not None and len(results[0].keypoints.xy) > 0:
            kpts_2d = results[0].keypoints.xy[0].cpu().numpy() 
            
            kpts_3d = []
            for kpt in kpts_2d:
                x, y = int(kpt[0]), int(kpt[1])
                # Ensure the pixel is within physical bounds
                if 0 <= x < self.intrinsics.width and 0 <= y < self.intrinsics.height:
                    depth = depth_frame.get_distance(x, y)
                    if depth > 0:
                        pt_3d = rs.rs2_deproject_pixel_to_point(self.intrinsics, [x, y], depth)
                        kpts_3d.append(pt_3d)
                    else:
                        kpts_3d.append([np.nan, np.nan, np.nan]) # Dead zone handling
                else:
                    kpts_3d.append([np.nan, np.nan, np.nan])
            
            if len(kpts_3d) == 21:
                self.current_keypoints_3d = np.array(kpts_3d)
                
        return True
        
    def _get_palm_tf(self):
        """Computes the 4x4 matrix of the palm relative to the camera."""
        if self.current_keypoints_3d is None:
            return np.eye(4)
            
        p0 = self.current_keypoints_3d[0]   # Wrist
        p5 = self.current_keypoints_3d[5]   # Index MCP
        p17 = self.current_keypoints_3d[17] # Pinky MCP
        
        if np.isnan(p0).any() or np.isnan(p5).any() or np.isnan(p17).any():
             return np.eye(4)
             
        # Derive spatial axes using cross products
        v1 = p5 - p0
        v2 = p17 - p0
        
        z_axis = np.cross(v1, v2)
        norm_z = np.linalg.norm(z_axis)
        if norm_z < 1e-6:
            return np.eye(4)
        z_axis = z_axis / norm_z
        
        y_axis = v1
        norm_y = np.linalg.norm(y_axis)
        if norm_y < 1e-6:
            return np.eye(4)
        y_axis = y_axis / norm_y
        
        x_axis = np.cross(y_axis, z_axis)
        x_axis = x_axis / np.linalg.norm(x_axis)
        
        T = np.eye(4)
        T[:3, 0] = x_axis
        T[:3, 1] = y_axis
        T[:3, 2] = z_axis
        T[:3, 3] = p0
        return T

    def _transform_points(self, points, reference_frame):
        """Internal helper to shift points to requested frame."""
        if points is None or len(points) == 0:
            return points
            
        N = points.shape[0]
        points_homo = np.hstack([points, np.ones((N, 1))]).T 
        
        if reference_frame == "camera":
            return points 
            
        elif reference_frame == "world":
            transformed = self.cam_to_world_tf @ points_homo
            return transformed[:3, :].T
            
        elif reference_frame == "palm":
            cam_to_palm_tf = np.linalg.inv(self._get_palm_tf())
            transformed = cam_to_palm_tf @ points_homo
            return transformed[:3, :].T
            
        else:
            raise ValueError(f"Unknown frame: {reference_frame}")

    def return_palm_pose(self, reference_frame="world"):
        """Returns the 4x4 matrix of the palm pose."""
        if self.current_keypoints_3d is None:
            return None
            
        cam_to_palm_tf = self._get_palm_tf()
        
        if reference_frame == "camera":
            return cam_to_palm_tf
        elif reference_frame == "world":
            return self.cam_to_world_tf @ cam_to_palm_tf
        elif reference_frame == "palm":
            return np.eye(4) 
        else:
            raise ValueError(f"Unknown frame: {reference_frame}")
            
    def return_fingertip_positions(self, reference_frame="palm"):
        """
        Returns the 3D coordinates of the 5 fingertips (Thumb, Index, Middle, Ring, Pinky).
        Standard Indices: 4, 8, 12, 16, 20
        """
        if self.current_keypoints_3d is None:
            return None
            
        fingertip_indices = [4, 8, 12, 16, 20]
        fingertips_cam = self.current_keypoints_3d[fingertip_indices]
        
        return self._transform_points(fingertips_cam, reference_frame)