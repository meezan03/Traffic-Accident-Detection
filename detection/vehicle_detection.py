
import cv2

from ultralytics import YOLO


class VehicleDetector:

    def __init__(self, model_path="yolov8n.pt"):

        print("Loading YOLO model...")

        self.model = YOLO(model_path)

        # COCO classes:
        # 0 = person
        # 2 = car
        # 3 = motorcycle
        # 5 = bus
        # 7 = truck
        self.target_classes = [0, 2, 3, 5, 7]

        self.confidence_threshold = 0.20
        self.image_size = 416

        print("YOLO + ByteTrack detector initialized!")

    def detect(self, frame):

        results = self.model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=self.image_size,
            conf=self.confidence_threshold,
            iou=0.50,
            classes=self.target_classes,
            device="cpu",
            max_det=100,
            agnostic_nms=True,
            verbose=False
        )

        result = results[0]

        detections = []

        if result.boxes is not None:

            boxes = result.boxes

            if boxes.id is not None:
                track_ids = boxes.id.int().cpu().tolist()
            else:
                track_ids = [None] * len(boxes)

            for index, box in enumerate(boxes):

                class_id = int(box.cls[0].item())

                confidence = float(box.conf[0].item())

                bbox = list(map(
                    int,
                    box.xyxy[0].tolist()
                ))

                track_id = track_ids[index]

                class_name = self.model.names[class_id]

                detections.append({

                    # Use ByteTrack's original ID directly
                    "track_id": track_id,

                    "bytetrack_id": track_id,

                    "class_id": class_id,
                    "class_name": class_name,

                    "raw_class_id": class_id,
                    "raw_class_name": class_name,

                    "confidence": round(confidence, 3),

                    "bbox": bbox

                })

        # Draw detections
        annotated_frame = frame.copy()

        for obj in detections:

            x1, y1, x2, y2 = obj["bbox"]

            label = (
                f"ID:{obj['track_id']} "
                f"{obj['class_name']} "
                f"{obj['confidence']:.2f}"
            )

            cv2.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                label,
                (x1, max(y1 - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1,
                cv2.LINE_AA
            )

        return annotated_frame, detections
