
import json
from pathlib import Path
import cv2
import time
import os
import math

from collections import defaultdict, deque

from detection.vehicle_detection import VehicleDetector
from detection.object_tracking import TrajectoryTracker
from accident.accident_detection import AccidentDetector

from evidence.evidence_storage import save_evidence
from alerts.notification import send_notification


# ==================================================
# 1. CONFIGURATION
# ==================================================

VIDEO_PATH = "videos/traffic.mp4"

USE_WEBCAM = False

FRAME_WIDTH = 480

ACCIDENT_THRESHOLD = 0.60

DEBUG_START_TIME = 13.0
DEBUG_END_TIME = 22.0

MOVEMENT_HISTORY = 10
STOP_DISTANCE = 12
MOVEMENT_DISTANCE = 25


# ==================================================
# 2. INITIALIZE DETECTOR AND TRACKER
# ==================================================

print("\nInitializing Traffic Accident Detection System...")

detector = VehicleDetector("yolov8n.pt")

trajectory_tracker = TrajectoryTracker(
    max_history=100,
    max_lost_frames=30
)


# ==================================================
# 3. OPEN VIDEO SOURCE
# ==================================================

if USE_WEBCAM:
    cap = cv2.VideoCapture(0)
else:
    if not os.path.exists(VIDEO_PATH):
        print("ERROR: Traffic video not found!")
        raise SystemExit

    cap = cv2.VideoCapture(VIDEO_PATH)


if not cap.isOpened():
    print("ERROR: Unable to open video source!")
    raise SystemExit


# ==================================================
# 4. INITIALIZE ACCIDENT DETECTOR
# ==================================================

source_fps = cap.get(cv2.CAP_PROP_FPS)

if source_fps <= 0:
    source_fps = 25.0

accident_detector = AccidentDetector(
    fps=source_fps
)

print(f"\nVideo FPS: {source_fps:.2f}")
print("Traffic Accident Detection System Started!")

print("\nControls:")
print("Q - Quit")
print("P - Pause / Resume")


# ==================================================
# 5. TRACK ACCIDENTS AND POST-COLLISION BEHAVIOUR
# ==================================================

confirmed_track_ids = set()
dashboard_accidents = []

movement_history = defaultdict(
    lambda: deque(maxlen=MOVEMENT_HISTORY)
)

post_collision_watch = {}

frame_count = 0
previous_time = time.time()


# ==================================================
# 6. POST-COLLISION BEHAVIOUR
# ==================================================

def update_post_collision(detections, risk_reports):

    current_objects = {}

    for obj in detections:

        track_id = obj.get("track_id")

        if track_id is None:
            continue

        x1, y1, x2, y2 = obj["bbox"]

        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2

        movement_history[track_id].append(
            (center_x, center_y)
        )

        current_objects[track_id] = obj

    for report in risk_reports:

        track_id = report.get("track_id")

        if track_id is None:
            continue

        if report.get("candidate") or report.get("confirmed"):

            if track_id not in post_collision_watch:

                movement_history[track_id].clear()

                post_collision_watch[track_id] = {
                    "state": "MONITORING",
                    "last_printed_state": "MONITORING"
                }

                print(
                    f"\nPost-collision monitoring started "
                    f"for Track ID: {track_id}"
                )

    for track_id, watch in list(post_collision_watch.items()):

        if track_id not in current_objects:
            continue

        positions = movement_history[track_id]

        if len(positions) < MOVEMENT_HISTORY:
            continue

        distance = math.dist(
            positions[0],
            positions[-1]
        )

        previous_state = watch["state"]

        if distance <= STOP_DISTANCE:

            if previous_state == "MONITORING":
                watch["state"] = "STOPPED"

        elif distance >= MOVEMENT_DISTANCE:

            if previous_state == "STOPPED":
                watch["state"] = "MOVING AGAIN"

        if watch["state"] != watch["last_printed_state"]:

            print(
                f"\nPOST-COLLISION BEHAVIOUR"
                f"\nTrack ID: {track_id}"
                f"\nVehicle: {current_objects[track_id]['class_name']}"
                f"\nState: {watch['state']}"
                f"\nMovement distance: {distance:.1f} pixels"
            )

            watch["last_printed_state"] = watch["state"]


# ==================================================
# 7. VIDEO PROCESSING LOOP
# ==================================================

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("\nVideo processing completed.")
            break

        frame_count += 1

        height, width = frame.shape[:2]

        new_height = int(
            height * FRAME_WIDTH / width
        )

        frame = cv2.resize(
            frame,
            (FRAME_WIDTH, new_height)
        )

        # YOLO + BYTETRACK

        annotated_frame, detections = detector.detect(frame)

        video_time = cap.get(
            cv2.CAP_PROP_POS_MSEC
        ) / 1000.0

        # DETECTION DEBUG OUTPUT

        if DEBUG_START_TIME <= video_time <= DEBUG_END_TIME:

            print(f"\nTIME: {video_time:.2f}s")

            for obj in detections:

                print(
                    f"ID: {obj.get('track_id')} "
                    f"| CLASS: {obj.get('class_name')} "
                    f"| CONF: {obj.get('confidence')} "
                    f"| BBOX: {obj.get('bbox')}"
                )

        # OBJECT TRAJECTORY TRACKING

        annotated_frame, trajectory_count = trajectory_tracker.update(
            annotated_frame,
            detections
        )

        # ACCIDENT RISK AND SEVERITY ANALYSIS

        risk_reports = accident_detector.analyze(
            detections,
            trajectory_tracker
        )

        # ACCIDENT ANALYSIS DEBUG OUTPUT

        if DEBUG_START_TIME <= video_time <= DEBUG_END_TIME:

            print("\n========== ACCIDENT ANALYSIS ==========")

            for report in risk_reports:

                print(
                    f"ID: {report.get('track_id')} "
                    f"| CLASS: {report.get('class_name', 'Unknown')} "
                    f"| Score: {report.get('accident_score', 0):.3f} "
                    f"| Average: {report.get('average_score', 0):.3f} "
                    f"| IoU: {report.get('overlap', 0):.3f} "
                    f"| Deceleration: {report.get('deceleration', 0):.3f} "
                    f"| Heading: {report.get('heading_change', 0):.2f} "
                    f"| Immobility: {report.get('immobility', 0):.3f} "
                    f"| Vulnerable: {report.get('vulnerable_user', 0):.1f} "
                    f"| Severity Index: {report.get('severity_index', 0):.3f} "
                    f"| Severity: {report.get('severity', 'N/A')} "
                    f"| Candidate: {report.get('candidate', False)} "
                    f"| Confirmed: {report.get('confirmed', False)} "
                    f"| Partner: {report.get('collision_partner')} "
                    f"| Pair Score: {report.get('pair_score', 0):.3f} "
                    f"| Pair Candidate: {report.get('pair_candidate', False)} "
                    f"| Pair Confirmed: {report.get('pair_confirmed', False)}"
                )

            print("=======================================")

        # POST-COLLISION BEHAVIOUR

        update_post_collision(
            detections,
            risk_reports
        )

        # COUNT CANDIDATES

        candidate_count = sum(
            1
            for report in risk_reports
            if report.get("candidate", False)
        )

        # PROCESS CONFIRMED ACCIDENTS

        for report in risk_reports:

            track_id = report["track_id"]

            score = report["accident_score"]

            confirmed = report.get("confirmed", False)

            severity_index = report.get("severity_index", 0.0)

            severity_level = report.get(
                "severity",
                "P3 - LOW"
            )

            if score >= ACCIDENT_THRESHOLD:

                print(
                    "\nHIGH ACCIDENT SCORE DETECTED"
                    f"\nTrack ID: {track_id}"
                    f"\nScore: {score:.3f}"
                    f"\nCandidate: {report.get('candidate', False)}"
                    f"\nConfirmed: {confirmed}"
                )

            if confirmed and track_id not in confirmed_track_ids:

                confirmed_track_ids.add(track_id)
                
                # SAVE ACCIDENT EVIDENCE

                save_evidence(
                    annotated_frame,
                    track_id,
                    severity_level,
                    video_time
                )
                
                send_notification(
                    track_id,
                    report.get("class_name", "Unknown"),
                    severity_level,
                    video_time,
                    f"evidence/accident_track_{track_id}_{video_time:.2f}s.jpg"
                )

                dashboard_accidents.append({
                    "Track ID": track_id,
                    "Vehicle": report.get("class_name", "Unknown"),
                    "Accident Score": round(score, 3),
                    "Severity Index": round(severity_index, 3),
                    "Severity": severity_level
                })

                print("\n" + "=" * 55)
                print("             ACCIDENT CONFIRMED")
                print("=" * 55)

                print("Track ID:", track_id)
                print("Vehicle:", report.get("class_name", "Unknown"))
                print("Accident Score:", f"{score:.3f}")
                print("Severity Index:", f"{severity_index:.3f}")
                print("Severity Level:", severity_level)
                print("Reasons:", report.get("reasons", []))

                print("=" * 55)

        confirmed_count = len(confirmed_track_ids)

        # ==========================================
        # UPDATE DASHBOARD DATA
        # ==========================================

        dashboard_data = {
            "total_objects": len(detections),
            "active_trajectories": trajectory_count,
            "risk_candidates": candidate_count,
            "confirmed_accidents": confirmed_count,

            "p1_count": sum(
                1 for a in dashboard_accidents
                if a["Severity"] == "P1 - CRITICAL"
            ),

            "p2_count": sum(
                1 for a in dashboard_accidents
                if a["Severity"] == "P2 - MODERATE"
            ),

            "p3_count": sum(
                1 for a in dashboard_accidents
                if a["Severity"] == "P3 - LOW"
            ),

            "recent_accidents": dashboard_accidents[-10:][::-1]
        }

        dashboard_folder = Path("dashboard")
        dashboard_folder.mkdir(exist_ok=True)

        data_file = dashboard_folder / "dashboard_data.json"

        with open(data_file, "w", encoding="utf-8") as file:
            json.dump(dashboard_data, file, indent=4)
        # FPS CALCULATION

        current_time = time.time()

        elapsed = current_time - previous_time

        fps = 1 / elapsed if elapsed > 0 else 0

        previous_time = current_time

        # DISPLAY SYSTEM INFORMATION

        cv2.putText(
            annotated_frame,
            f"FPS: {fps:.2f}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Objects Detected: {len(detections)}",
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Trajectories: {trajectory_count}",
            (15, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Risk Candidates: {candidate_count}",
            (15, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 165, 255),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Confirmed Accidents: {confirmed_count}",
            (15, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

        # DISPLAY RISK INFORMATION ON VEHICLES

        for report in risk_reports:

            if (
                not report.get("candidate", False)
                and not report.get("confirmed", False)
            ):
                continue

            track_id = report["track_id"]

            score = report["accident_score"]

            severity_level = report.get(
                "severity",
                "P3 - LOW"
            )

            matching_obj = next(
                (
                    obj for obj in detections
                    if obj.get("track_id") == track_id
                ),
                None
            )

            if matching_obj is None:
                continue

            x1, y1, x2, y2 = matching_obj["bbox"]

            if report.get("confirmed", False):

                label = (
                    f"ID {track_id} CONFIRMED "
                    f"{severity_level}"
                )

                color = (0, 0, 255)

            else:

                label = f"ID {track_id} RISK {score:.2f}"

                color = (0, 165, 255)

            cv2.putText(
                annotated_frame,
                label,
                (int(x1), max(20, int(y1) - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

        # DISPLAY VIDEO

        cv2.imshow(
            "YOLO Traffic Accident Detection System",
            annotated_frame
        )

        # KEYBOARD CONTROLS

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):

            print("\nExiting system...")
            break

        elif key == ord("p"):

            print("\nVideo paused. Press any key to resume.")

            cv2.waitKey(0)

            print("Video resumed.")

finally:

    cap.release()

    cv2.destroyAllWindows()

    print("\nTraffic detection stopped successfully.")
