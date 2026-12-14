# Traffic Accident Detection System

An AI-powered traffic accident detection system built using Python, OpenCV, YOLOv8 and Streamlit. The system detects and tracks vehicles, analyzes their movement, identifies potential accidents, confirms accident events, classifies their severity and generates alerts with visual evidence.

## Features

- **Vehicle Detection:** Detects cars, motorcycles, buses, trucks and people using YOLOv8.
- **Object Tracking:** Tracks detected objects using ByteTrack and trajectory tracking.
- **Accident Detection:** Analyzes vehicle movement, deceleration, overlap, heading changes and immobility to identify potential accidents.
- **Accident Confirmation:** Uses confirmation conditions to distinguish accident candidates from confirmed events.
- **Severity Classification:** Classifies confirmed accidents into three levels:
  - P1 – Critical
  - P2 – Moderate
  - P3 – Low
- **Evidence Storage:** Saves annotated images of confirmed accidents.
- **Desktop Notifications:** Displays Windows notifications when an accident is confirmed.
- **Notification Logs:** Stores accident alert details in a log file.
- **Live Dashboard:** Displays detection statistics, accident counts and recent accident records using Streamlit.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.11 | Core programming language |
| OpenCV | Video processing and image handling |
| YOLOv8 | Object detection |
| ByteTrack | Object tracking |
| Streamlit | Monitoring dashboard |
| Plyer | Desktop notifications |
| SQLite | Local database file |

## Project Structure

```text
Traffic-Accident-Detection/
│
├── accident/
│   ├── accident_detection.py
│   └── severity.py
│
├── alerts/
│   ├── notification.py
│   └── notifications.log
│
├── dashboard/
│   ├── app.py
│   └── dashboard_data.json
│
├── database/
│   └── events.db
│
├── detection/
│   ├── object_tracking.py
│   └── vehicle_detection.py
│
├── evidence/
│   ├── evidence_storage.py
│   └── accident images
│
├── models/
│
├── videos/
│   └── traffic.mp4
│
├── main.py
├── requirements.txt
├── yolov8n.pt
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project directory

```bash
cd Traffic-Accident-Detection
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## Running the Project

The application uses two terminals: one for the detection system and another for the dashboard.

### Terminal 1 – Start the dashboard

```bash
python -m streamlit run dashboard/app.py
```

Streamlit will provide a local URL, usually:

```text
http://localhost:8501
```

### Terminal 2 – Start accident detection

```bash
python main.py
```

The system will start processing the configured traffic video.

## System Workflow

1. Read the traffic video using OpenCV.
2. Detect vehicles and people using YOLOv8.
3. Track detected objects using ByteTrack.
4. Analyze object trajectories and movement patterns.
5. Calculate accident risk scores.
6. Confirm potential accident events.
7. Classify confirmed accident severity.
8. Save visual evidence.
9. Generate desktop notifications and notification logs.
10. Update the Streamlit dashboard.

## Output

The system produces:

- Annotated traffic video frames.
- Vehicle tracking information.
- Accident risk and confirmation reports.
- Severity classifications.
- Saved accident evidence images.
- Desktop notifications.
- Notification history.
- Dashboard statistics and recent accident records.

## Requirements

- Python 3.11
- Windows operating system for desktop notifications
- Webcam or traffic video input
- YOLOv8 model weights (`yolov8n.pt`)

## Future Improvements

- Train a custom vehicle detection model for Indian traffic conditions.
- Improve accident detection accuracy using a larger traffic dataset.
- Add real-time CCTV camera support.
- Improve dashboard analytics and historical reporting.
- Integrate remote alert delivery.

## Project Status

Core vehicle detection, tracking, accident confirmation, severity classification, evidence storage, dashboard integration and desktop notifications have been implemented and integration-tested.

---

**Developed as an AI-based Traffic Accident Detection project using Python and Computer Vision.**