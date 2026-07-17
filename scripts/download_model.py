import urllib.request
from pathlib import Path

def download_model():
    """
    Downloads a community-trained YOLO hand pose estimation model (21 keypoints)
    and places it in the repository's models/ directory.
    """
    # Resolve the directory where this script is located (scripts/)
    script_dir = Path(__file__).resolve().parent
    
    # Navigate up one level to the repository root
    repo_root = script_dir.parent
    
    # Define and create the models directory
    models_dir = repo_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    
    # Define the target file path
    model_filename = "yolo11n-pose-hands.pt"
    model_path = models_dir / model_filename
    
    # Replace this URL with the direct raw link to your specific hosted weights.
    # This currently points to a placeholder community model repository.
    model_url = "https://github.com/chrismuntean/YOLO11n-pose-hands/raw/main/best.pt"
    
    if model_path.exists():
        print(f"Model already exists at {model_path}. Skipping download.")
        return

    print(f"Downloading hand pose model to {model_path}...")
    print(f"Source: {model_url}")
    
    try:
        # A standard User-Agent prevents blocks from common hosting platforms like GitHub
        req = urllib.request.Request(model_url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response, open(model_path, 'wb') as out_file:
            out_file.write(response.read())
        print("Download complete!")
        
    except Exception as e:
        print(f"Failed to download model: {e}")
        print("Please verify the model URL and your internet connection.")

if __name__ == "__main__":
    download_model()