from accident.severity import classify_severity
from collections import defaultdict, deque
import math


class AccidentDetector:

    def __init__(
        self,
        fps=30,
        overlap_threshold=0.15,
        deceleration_threshold=0.50,
        heading_threshold=25,
        candidate_score_threshold=0.35,
        confirmation_threshold=0.60,
        confirmation_duration=1.0,
        confirmation_window=4.0
    ):
        self.fps = fps

        self.overlap_threshold = overlap_threshold
        self.deceleration_threshold = deceleration_threshold
        self.heading_threshold = heading_threshold

        self.candidate_score_threshold = candidate_score_threshold
        self.confirmation_threshold = confirmation_threshold
        self.confirmation_duration = confirmation_duration
        self.confirmation_window = confirmation_window

        self.score_history = defaultdict(
            lambda: deque(maxlen=int(fps * 5))
        )

        self.candidate_start_time = {}
        self.confirmed_ids = set()

        self.pair_history = {}
        self.confirmed_pairs = set()

        self.current_frame = 0

        print("Accident detector initialized with pair logic!")

    def calculate_iou(self, box1, box2):

        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])

        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)

        area1 = max(0, box1[2] - box1[0]) * max(
            0, box1[3] - box1[1]
        )

        area2 = max(0, box2[2] - box2[0]) * max(
            0, box2[3] - box2[1]
        )

        union = area1 + area2 - intersection

        if union <= 0:
            return 0.0

        return intersection / union

    def calculate_center(self, bbox):

        x1, y1, x2, y2 = bbox

        return (
            (x1 + x2) / 2,
            (y1 + y2) / 2
        )

    def calculate_distance(self, p1, p2):

        return math.sqrt(
            (p1[0] - p2[0]) ** 2 +
            (p1[1] - p2[1]) ** 2
        )

    def calculate_deceleration(self, track_id, trajectories):

        points = trajectories.trajectories.get(track_id, [])

        if len(points) < 3:
            return 0.0

        p1 = points[-3]
        p2 = points[-2]
        p3 = points[-1]

        v1 = self.calculate_distance(p1, p2)
        v2 = self.calculate_distance(p2, p3)

        if v1 <= 0:
            return 0.0

        deceleration = (v1 - v2) / v1

        return max(0.0, min(1.0, deceleration))

    def calculate_heading_change(self, track_id, trajectories):

        points = trajectories.trajectories.get(track_id, [])

        if len(points) < 3:
            return 0.0

        p1 = points[-3]
        p2 = points[-2]
        p3 = points[-1]

        angle1 = math.atan2(
            p2[1] - p1[1],
            p2[0] - p1[0]
        )

        angle2 = math.atan2(
            p3[1] - p2[1],
            p3[0] - p2[0]
        )

        difference = abs(
            math.degrees(angle2 - angle1)
        )

        if difference > 180:
            difference = 360 - difference

        return difference

    def calculate_immobility(self, track_id, trajectories):

        points = trajectories.trajectories.get(track_id, [])

        if len(points) < 5:
            return 0.0

        recent_points = list(points)[-5:]

        movement = 0

        for i in range(1, len(recent_points)):
            movement += self.calculate_distance(
                recent_points[i - 1],
                recent_points[i]
            )

        if movement < 5:
            return 1.0

        return max(0.0, 1.0 - movement / 50)

    def detect_vulnerable_road_user(self, class_name):

        if class_name in ["person", "motorcycle", "bicycle"]:
            return 1.0

        return 0.0

    def calculate_accident_score(
        self,
        overlap,
        deceleration,
        heading,
        immobility,
        vulnerable
    ):

        heading_score = min(heading / 180.0, 1.0)

        score = (
            0.30 * overlap +
            0.25 * deceleration +
            0.15 * heading_score +
            0.20 * immobility +
            0.10 * vulnerable
        )

        return min(1.0, score)

    def calculate_severity(self, report):

        severity_index = (
            0.35 * report["deceleration"] +
            0.25 * report["overlap"] +
            0.25 * report["immobility"] +
            0.15 * report["vulnerable_user"]
        )

        severity = classify_severity(severity_index)

        return severity_index, severity
        
        

    def confirm_accident(self, track_id, score, candidate, video_time):

        if not candidate:
            self.candidate_start_time.pop(track_id, None)
            return False

        if track_id in self.confirmed_ids:
            return True

        if track_id not in self.candidate_start_time:
            self.candidate_start_time[track_id] = video_time

        start_time = self.candidate_start_time[track_id]

        duration = video_time - start_time

        if (
            duration >= self.confirmation_duration
            and score >= self.confirmation_threshold
        ):
            self.confirmed_ids.add(track_id)
            return True

        return False

    def analyze_vehicle_pairs(self, detections, trajectories):

        pair_reports = {}

        vehicle_classes = {
            "car",
            "motorcycle",
            "bus",
            "truck",
            "bicycle"
        }

        vehicles = [
            obj for obj in detections
            if obj["track_id"] is not None
            and obj["class_name"] in vehicle_classes
        ]

        for i in range(len(vehicles)):

            for j in range(i + 1, len(vehicles)):

                obj1 = vehicles[i]
                obj2 = vehicles[j]

                id1 = obj1["track_id"]
                id2 = obj2["track_id"]

                pair_key = tuple(sorted((id1, id2)))

                box1 = obj1["bbox"]
                box2 = obj2["bbox"]

                center1 = self.calculate_center(box1)
                center2 = self.calculate_center(box2)

                distance = self.calculate_distance(
                    center1,
                    center2
                )

                iou = self.calculate_iou(box1, box2)

                width1 = box1[2] - box1[0]
                height1 = box1[3] - box1[1]

                width2 = box2[2] - box2[0]
                height2 = box2[3] - box2[1]

                scale = max(
                    math.sqrt(width1 ** 2 + height1 ** 2),
                    math.sqrt(width2 ** 2 + height2 ** 2),
                    1
                )

                normalized_distance = distance / scale

                x_gap = max(
                    0,
                    max(box1[0], box2[0]) -
                    min(box1[2], box2[2])
                )

                y_gap = max(
                    0,
                    max(box1[1], box2[1]) -
                    min(box1[3], box2[3])
                )

                gap = math.sqrt(x_gap ** 2 + y_gap ** 2)

                previous_data = self.pair_history.get(pair_key)

                approaching = False

                if previous_data is not None:

                    previous_distance = previous_data["distance"]

                    if previous_distance - normalized_distance >= 0.04:
                        approaching = True

                contact = (
                    iou >= 0.01
                    or gap <= 3
                    or normalized_distance <= 0.55
                )

                deceleration1 = self.calculate_deceleration(
                    id1, trajectories
                )

                deceleration2 = self.calculate_deceleration(
                    id2, trajectories
                )

                heading1 = self.calculate_heading_change(
                    id1, trajectories
                )

                heading2 = self.calculate_heading_change(
                    id2, trajectories
                )

                max_deceleration = max(
                    deceleration1,
                    deceleration2
                )

                max_heading = max(
                    heading1,
                    heading2
                )

                impact_evidence = (
                    max_deceleration >= 0.25
                    or max_heading >= 18
                )

                pair_score = (
                    0.35 * min(iou / 0.30, 1.0)
                    + 0.25 * (1.0 if approaching else 0.0)
                    + 0.20 * (1.0 if contact else 0.0)
                    + 0.20 * max(
                        max_deceleration,
                        min(max_heading / 90.0, 1.0)
                    )
                )

                pair_candidate = (
                    approaching
                    and contact
                    and impact_evidence
                )

                previous_candidates = 0

                if previous_data is not None:
                    previous_candidates = previous_data[
                        "candidate_count"
                    ]

                candidate_count = (
                    previous_candidates + 1
                    if pair_candidate
                    else 0
                )

                pair_confirmed = (
                    pair_key in self.confirmed_pairs
                    or candidate_count >= 2
                )

                if pair_confirmed:
                    self.confirmed_pairs.add(pair_key)

                self.pair_history[pair_key] = {
                    "distance": normalized_distance,
                    "candidate_count": candidate_count
                }

                report = {
                    "track_id": id1,
                    "collision_partner": id2,
                    "pair_score": round(pair_score, 3),
                    "pair_candidate": pair_candidate,
                    "pair_confirmed": pair_confirmed
                }

                pair_reports[id1] = report

                report2 = {
                    "track_id": id2,
                    "collision_partner": id1,
                    "pair_score": round(pair_score, 3),
                    "pair_candidate": pair_candidate,
                    "pair_confirmed": pair_confirmed
                }

                pair_reports[id2] = report2

        return pair_reports

    def analyze(self, detections, trajectories):

        self.current_frame = trajectories.frame_count

        video_time = self.current_frame / self.fps

        reports = []

        pair_reports = self.analyze_vehicle_pairs(
            detections,
            trajectories
        )

        for obj in detections:

            track_id = obj["track_id"]

            if track_id is None:
                continue

            class_name = obj["class_name"]

            deceleration = self.calculate_deceleration(
                track_id,
                trajectories
            )

            heading = self.calculate_heading_change(
                track_id,
                trajectories
            )

            immobility = self.calculate_immobility(
                track_id,
                trajectories
            )

            overlap = 0.0

            for other in detections:

                if other["track_id"] == track_id:
                    continue

                overlap = max(
                    overlap,
                    self.calculate_iou(
                        obj["bbox"],
                        other["bbox"]
                    )
                )

            vulnerable = self.detect_vulnerable_road_user(
                class_name
            )

            score = self.calculate_accident_score(
                overlap,
                deceleration,
                heading,
                immobility,
                vulnerable
            )

            self.score_history[track_id].append(score)

            average_score = sum(
                self.score_history[track_id]
            ) / len(self.score_history[track_id])

            motion_evidence = (
                deceleration >= self.deceleration_threshold
                or heading >= self.heading_threshold
                or immobility >= 0.70
            )

            overlap_evidence = overlap >= self.overlap_threshold

            vulnerable_evidence = vulnerable > 0

            individual_candidate = (
                score >= self.candidate_score_threshold
                and (
                    motion_evidence
                    or overlap_evidence
                    or vulnerable_evidence
                )
            )

            individual_confirmed = self.confirm_accident(
                track_id,
                score,
                individual_candidate,
                video_time
            )

            pair_data = pair_reports.get(
                track_id,
                {}
            )

            pair_candidate = pair_data.get(
                "pair_candidate",
                False
            )

            pair_confirmed = pair_data.get(
                "pair_confirmed",
                False
            )

            candidate = (
                individual_candidate
                or pair_candidate
                or pair_confirmed
            )

            confirmed = (
                individual_confirmed
                or pair_confirmed
            )

            report = {
                "track_id": track_id,
                "class_name": class_name,
                "accident_score": round(score, 3),
                "average_score": round(average_score, 3),
                "overlap": round(overlap, 3),
                "deceleration": round(deceleration, 3),
                "heading_change": round(heading, 2),
                "immobility": round(immobility, 3),
                "vulnerable_user": vulnerable,
                "candidate": candidate,
                "confirmed": confirmed,
                "collision_partner": pair_data.get(
                    "collision_partner"
                ),
                "pair_score": pair_data.get(
                    "pair_score",
                    0.0
                ),
                "pair_candidate": pair_candidate,
                "pair_confirmed": pair_confirmed
            }

            severity_index, severity = self.calculate_severity(
                report
            )

            report["severity_index"] = round(
                severity_index, 3
            )

            report["severity"] = severity

            reports.append(report)

        return reports
