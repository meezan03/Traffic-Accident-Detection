import cv2
import numpy as np

from collections import defaultdict, deque


class TrajectoryTracker:

    def __init__(self, max_history=30, max_lost_frames=30):

        # Store the recent centre positions of each tracked object
        self.trajectories = defaultdict(
            lambda: deque(maxlen=max_history)
        )

        # Remember the last frame in which each ID was detected
        self.last_seen = {}

        self.max_lost_frames = max_lost_frames

        self.frame_count = 0

        print("Trajectory tracker initialized!")

    def update(self, frame, detections):

        self.frame_count += 1

        active_ids = set()

        # Process each tracked object
        for obj in detections:

            track_id = obj["track_id"]

            # Skip objects without a tracking ID
            if track_id is None:
                continue

            active_ids.add(track_id)

            x1, y1, x2, y2 = obj["bbox"]

            # Calculate the centre of the bounding box
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            center = (center_x, center_y)

            # Save the object's current position
            self.trajectories[track_id].append(center)

            self.last_seen[track_id] = self.frame_count

        # Remove histories of objects missing for too long
        expired_ids = []

        for track_id, last_frame in self.last_seen.items():

            if self.frame_count - last_frame > self.max_lost_frames:
                expired_ids.append(track_id)

        for track_id in expired_ids:

            self.trajectories.pop(track_id, None)

            self.last_seen.pop(track_id, None)

        # Draw trajectories
        for track_id, points in self.trajectories.items():

            if len(points) < 2:
                continue

            # Generate a consistent colour for each tracking ID
            color = (
                (track_id * 37) % 255,
                (track_id * 17) % 255,
                (track_id * 29) % 255
            )

            # Convert stored positions into a NumPy array
            points_array = np.array(
                list(points),
                dtype=np.int32
            )

            # Draw the movement trail
            cv2.polylines(
                frame,
                [points_array],
                isClosed=False,
                color=color,
                thickness=2
            )

            # Highlight the latest position
            latest_point = points[-1]

            cv2.circle(
                frame,
                latest_point,
                5,
                color,
                -1
            )

        # Return the annotated frame and number of active trajectories
        active_trajectories = len(self.last_seen)

        return frame, active_trajectories
