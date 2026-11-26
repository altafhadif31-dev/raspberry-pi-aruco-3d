
from picamera2 import Picamera2
import cv2
import numpy as np
import time

# ==========================================
# 1. CAMERA SETUP
# ==========================================

cv2.setUseOptimized(True)
cv2.setNumThreads(2)

picam2 = Picamera2()

config = picam2.create_preview_configuration(
    main={
        "size": (640, 480),
        "format": "RGB888"
    }
)

picam2.configure(config)
picam2.start()

time.sleep(2)

# ==========================================
# 2. ARUCO DETECTOR SETUP
# ==========================================

aruco = cv2.aruco

dictionary = aruco.getPredefinedDictionary(
    aruco.DICT_4X4_50
)

parameters = aruco.DetectorParameters()

# Improve marker detection
parameters.adaptiveThreshWinSizeMin = 3
parameters.adaptiveThreshWinSizeMax = 53
parameters.adaptiveThreshWinSizeStep = 10

parameters.minMarkerPerimeterRate = 0.02
parameters.maxMarkerPerimeterRate = 4.0

parameters.cornerRefinementMethod = (
    aruco.CORNER_REFINE_SUBPIX
)

detector = aruco.ArucoDetector(
    dictionary,
    parameters
)

# ==========================================
# 3. CAMERA PARAMETERS
# ==========================================

# Approximate camera parameters.
# Replace with calibrated values for accurate 3D measurements.

fx = 500.0
fy = 500.0
cx = 320.0
cy = 240.0

camera_matrix = np.array([
    [fx, 0, cx],
    [0, fy, cy],
    [0, 0, 1]
], dtype=np.float64)

dist_coeffs = np.zeros((5, 1), dtype=np.float64)

# ==========================================
# 4. MARKER SIZE AND 3D COORDINATES
# ==========================================

# Actual width of the marker's OUTER BLACK SQUARE.
# Example: 10 cm = 0.10 metres.

marker_size = 0.10

half_size = marker_size / 2

# 3D coordinates of the four marker corners.
# Order: top-left, top-right, bottom-right, bottom-left.

object_points = np.array([
    [-half_size,  half_size, 0],
    [ half_size,  half_size, 0],
    [ half_size, -half_size, 0],
    [-half_size, -half_size, 0]
], dtype=np.float32)

# ==========================================
# 5. POSITION SMOOTHING
# ==========================================

# Smaller alpha = smoother but slower response.
# Larger alpha = faster response but more fluctuation.

alpha = 0.25

previous_positions = {}

# ==========================================
# 6. FPS CALCULATION
# ==========================================

previous_time = time.time()
fps = 0.0

print("2D and 3D ArUco detection started")
print("Press Q to exit")

# ==========================================
# 7. MAIN DETECTION LOOP
# ==========================================

try:

    while True:

        # Capture camera image
        frame_rgb = picam2.capture_array()

        # Convert RGB image to BGR for OpenCV display
        frame = cv2.cvtColor(
            frame_rgb,
            cv2.COLOR_RGB2BGR
        )

        # Convert image to grayscale for detection
        gray = cv2.cvtColor(
            frame_rgb,
            cv2.COLOR_RGB2GRAY
        )

        # Detect ArUco markers
        corners, ids, rejected = detector.detectMarkers(gray)

        # ==================================
        # 8. 2D MARKER DETECTION
        # ==================================

        if ids is not None:

            for marker_id, corner in zip(ids.flatten(), corners):

                # Get four detected corner coordinates
                image_points = corner.reshape(4, 2).astype(
                    np.float32
                )

                # Draw 2D marker boundary
                polygon = np.round(image_points).astype(
                    np.int32
                )

                cv2.polylines(
                    frame,
                    [polygon],
                    True,
                    (0, 255, 0),
                    2
                )

                # Calculate 2D centre
                center = np.mean(image_points, axis=0)

                center_x = int(center[0])
                center_y = int(center[1])

                cv2.circle(
                    frame,
                    (center_x, center_y),
                    5,
                    (0, 0, 255),
                    -1
                )

                # Display marker ID and 2D centre
                cv2.putText(
                    frame,
                    f"ID: {marker_id}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"2D Centre: ({center_x}, {center_y})",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

                # ==================================
                # 9. 3D POSE ESTIMATION
                # ==================================

                success, rvec, tvec = cv2.solvePnP(
                    object_points,
                    image_points,
                    camera_matrix,
                    dist_coeffs,
                    flags=cv2.SOLVEPNP_IPPE_SQUARE
                )

                if success:

                    # Extract 3D position
                    position = tvec.flatten()

                    # Smooth displayed position
                    if marker_id in previous_positions:

                        position = (
                            alpha * position
                            + (1 - alpha) * previous_positions[marker_id]
                        )

                    previous_positions[marker_id] = position.copy()

                    x, y, z = position

                    # Display 3D coordinates
                    cv2.putText(
                        frame,
                        f"X: {x:.2f} m",
                        (10, 100),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Y: {y:.2f} m",
                        (10, 130),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Z: {z:.2f} m",
                        (10, 160),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 0),
                        2
                    )

                    # Draw 3D coordinate axes
                    cv2.drawFrameAxes(
                        frame,
                        camera_matrix,
                        dist_coeffs,
                        rvec,
                        tvec,
                        marker_size * 0.5
                    )

        else:

            # Clear old positions when no marker is detected
            previous_positions.clear()

            cv2.putText(
                frame,
                "NO MARKER DETECTED",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        # ==================================
        # 10. DISPLAY FPS
        # ==================================

        current_time = time.time()
        elapsed = current_time - previous_time

        if elapsed > 0:
            current_fps = 1.0 / elapsed
            fps = 0.9 * fps + 0.1 * current_fps

        previous_time = current_time

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (480, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        # Display detection window
        cv2.imshow(
            "2D and 3D ArUco Detection",
            frame
        )

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:

    picam2.stop()
    cv2.destroyAllWindows()

    print("Detection stopped")
