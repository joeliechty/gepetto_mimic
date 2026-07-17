import time
import numpy as np
from gepetto_mimic.hand_tracker import HandTracker

def main():
    # Define an optional static transform (e.g., camera is 0.4m right, 0.2m above origin)
    world_to_cam = np.eye(4)
    world_to_cam[0, 3] = 0.4
    world_to_cam[2, 3] = 0.2 
    
    print("Initializing Hand Tracker...")
    # Replace 'yolo11n-pose.pt' with your specific community hand model
    tracker = HandTracker(model_path="yolo11n-pose.pt", world_to_cam_tf=world_to_cam)
    
    try:
        print("Starting pipeline. Press Ctrl+C to exit.")
        while True:
            # Block until frame arrives, map depth, and infer keypoints
            success = tracker.step()
            
            if success and tracker.current_keypoints_3d is not None:
                # Retrieve matrix in World frame
                palm_pose_world = tracker.return_palm_pose(reference_frame="world")
                print("\n--- Hand Detected ---")
                print("Palm Translation (World Frame):")
                print(np.round(palm_pose_world[:3, 3], 3))
                
                # Extract localized positions for tendon mimicry calculation
                fingertips_palm = tracker.return_fingertip_positions(reference_frame="palm")
                print("Fingertip Offsets (Palm Frame):")
                print(np.round(fingertips_palm, 3))
                
            time.sleep(0.01) # Yield slightly to prevent thread locking
            
    except KeyboardInterrupt:
        print("\nShutting down pipeline...")
        
    finally:
        tracker.stop()

if __name__ == "__main__":
    main()