
from pathlib import Path
from datetime import datetime

try:
    from plyer import notification as desktop_notification
except ImportError:
    desktop_notification = None


def send_notification(
    track_id,
    vehicle,
    severity,
    video_time,
    evidence_path
):
    alert_folder = Path("alerts")
    alert_folder.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    message = (
        "\n========== ACCIDENT ALERT ==========\n"
        f"Time: {timestamp}\n"
        f"Video Time: {video_time:.2f}s\n"
        f"Track ID: {track_id}\n"
        f"Vehicle: {vehicle}\n"
        f"Severity: {severity}\n"
        f"Evidence: {evidence_path}\n"
        "===================================\n"
    )

    # Print alert in terminal
    print(message)

    # Save alert in notification log
    log_file = alert_folder / "notifications.log"

    with open(log_file, "a", encoding="utf-8") as file:
        file.write(message)

    # Show Windows desktop notification
    if desktop_notification:
        try:
            desktop_notification.notify(
                title="Traffic Accident Detected!",
                message=(
                    f"Track ID: {track_id}\n"
                    f"Vehicle: {vehicle}\n"
                    f"Severity: {severity}"
                ),
                app_name="Traffic Accident Detection",
                timeout=10
            )

            print("Desktop notification sent successfully!")

        except Exception as error:
            print("Desktop notification failed:", error)

    else:
        print("PLYER not installed. Desktop notification unavailable.")
