import pytest

def test_hand_tracker_import():
    """
    Tests that the HandTracker class can be successfully imported
    from the gepetto_mimic package. 
    
    If pyrealsense2 or ultralytics fail to install or compile, 
    this import will fail.
    """
    try:
        from gepetto_mimic.hand_tracker import HandTracker
        
        # Verify it imported as a valid class
        assert HandTracker is not None
        
    except ImportError as e:
        pytest.fail(f"Failed to import HandTracker: {e}")