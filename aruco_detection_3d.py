
from picamera2 import Picamera2
import cv2
import numpy as np
import time

# ==========================================
# 1. CAMERA SETUP
# ==========================================

picam2 = Picamera2()

config = picam2.create_preview_configuration(
    main={"size": (640, 480), "format": "RGB888"}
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

# Improved detection parameters
parameters.adaptiveThreshWinSizeMin = 3
parameters.adaptiveThreshWinSizeMax = 53
parameters.adaptiveThreshWinSizeStep = 10

parameters.minMarkerPerimeterRate = 0.02

parameters.cornerRefinementMethod = (
    aruco.CORNER_REFINE_SUBPIX
)

detector = aruco.ArucoDetector(
    dictionary,
    parameters
)

# ==========================================
# 3. APPROXIMATE CAMERA PARAMETERS
# ==========================================

fx = 500
fy = 500
cx = 320
cy = 240

camera_matrix = np.array([
    [fx,  0, cx],
    [ 0, fy, cy],
    [ 0,  0,  1]
], dtype=np.float64)

# Assume zero lens distortion for now
dist_coeffs = np.zeros((5, 1))

# ==========================================
# 4. MARKER SIZE
# ==========================================

marker_size = 0.10  # Assumed 10 cm

half_size = marker_size / 2

# 3D coordinates of marker corners
object_points = np.array([
    [-half_size,  half_size, 0],
    [ half_size,  half_size, 0],
    [ half_size, -half_size, 0],
    [-half_size, -half_size, 0]
], dtype=np.float32)

# ==========================================
# 5. 3D ARUCO DETECTION
# ==========================================

print("3D ArUco Detection Started")

try:
    while True:

        # Capture camera frame
        frame = picam2.capture_array()

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_RGB2GRAY
        )

        # Detect ArUco markers
        corners, ids, rejected = detector.detectMarkers(gray)

        if ids is not None:

            aruco.drawDetectedMarkers(
                frame,
                corners,
                ids
            )

            for marker_id, corner in zip(ids.flatten(), corners):

                # Get detected marker corners
                image_points = corner.reshape(
                    4, 2
                ).astype(np.float32)

                # Estimate 3D pose
                success, rvec, tvec = cv2.solvePnP(
                    object_points,
                    image_points,
                    camera_matrix,
                    dist_coeffs
                )

                if success:

                    x, y, z = tvec.flatten()

                    # Display marker ID
                    cv2.putText(
                        frame,
                        f"ID: {marker_id}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

                    # Display XYZ position
                    cv2.putText(
                        frame,
                        f"X: {x:.2f} m",
                        (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Y: {y:.2f} m",
                        (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Z: {z:.2f} m",
                        (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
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

        # Display camera feed
        cv2.imshow(
            "3D ArUco Detection",
            frame
        )

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    picam2.stop()
    cv2.destroyAllWindows()
