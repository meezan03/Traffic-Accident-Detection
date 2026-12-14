
import cv2
from pathlib import Path


def save_evidence(frame, track_id, severity, video_time):

    evidence_folder = Path("evidence")
    evidence_folder.mkdir(exist_ok=True)

    filename = (
        f"accident_track_{track_id}_"
        f"{video_time:.2f}s.jpg"
    )

    image_path = evidence_folder / filename

    success = cv2.imwrite(
        str(image_path),
        frame
    )

    if success:
        print("\nEVIDENCE SAVED SUCCESSFULLY")
        print("Track ID:", track_id)
        print("Severity:", severity)
        print("Image:", image_path)

        return str(image_path)

    print("ERROR: Unable to save accident evidence.")

    return None
