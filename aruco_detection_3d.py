
from picamera2 import Picamera2
import cv2
import numpy as np
import time

# ==========================================
# 1. PERFORMANCE SETTINGS
# ==========================================

cv2.setNumThreads(2)

# ==========================================
# 2. CAMERA SETUP
# ==========================================

picam2 = Picamera2()

config = picam2.create_preview_configuration(
    main={"size": (640, 480), "format": "RGB888"}
)

picam2.configure(config)
picam2.start()
time.sleep(2)

# ==========================================
# 3. ARUCO DETECTOR SETUP
# ==========================================

aruco = cv2.aruco

dictionary = aruco.getPredefinedDictionary(
    aruco.DICT_4X4_50
)

parameters = aruco.DetectorParameters()

# Optimised detection parameters
parameters.adaptiveThreshWinSizeMin = 3
parameters.adaptiveThreshWinSizeMax = 23
parameters.adaptiveThreshWinSizeStep = 10

parameters.minMarkerPerimeterRate = 0.02

# Reduce corner refinement processing
parameters.cornerRefinementMethod = (
    aruco.CORNER_REFINE_NONE
)

detector = aruco.ArucoDetector(
    dictionary,
    parameters
)

# ==========================================
# 4. APPROXIMATE CAMERA PARAMETERS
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

dist_coeffs = np.zeros((5, 1))

# ==========================================
# 5. MARKER CONFIGURATION
# ==========================================

marker_size = 0.10  # Assumed 10 cm

half_size = marker_size / 2

object_points = np.array([
    [-half_size,  half_size, 0],
    [ half_size,  half_size, 0],
    [ half_size, -half_size, 0],
    [-half_size, -half_size, 0]
], dtype=np.float32)

# ==========================================
# 6. 3D DETECTION
# ==========================================

print("Optimised 3D ArUco Detection Started")

frame_count = 0
last_pose = None
pose_update_interval = 2

try:

    while True:

        frame = picam2.capture_array()

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_RGB2GRAY
        )

        # Detect markers
        corners, ids, rejected = detector.detectMarkers(gray)

        frame_count += 1

        if ids is not None:

            # Find marker ID 0 only
            for marker_id, corner in zip(ids.flatten(), corners):

                if marker_id != 0:
                    continue

                image_points = corner.reshape(
                    4, 2
                ).astype(np.float32)

                # Calculate 3D pose every second frame
                if frame_count % pose_update_interval == 0:

                    success, rvec, tvec = cv2.solvePnP(
                        object_points,
                        image_points,
                        camera_matrix,
                        dist_coeffs
                    )

                    if success:
                        last_pose = (rvec, tvec)

                # Draw marker boundary
                aruco.drawDetectedMarkers(
                    frame,
                    [corner]
                )

                # Display latest 3D position
                if last_pose is not None:

                    rvec, tvec = last_pose

                    x, y, z = tvec.flatten()

                    cv2.putText(
                        frame,
                        "ID: 0",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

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

        else:
            # Clear old position when marker disappears
            last_pose = None

        # Display camera
        cv2.imshow(
            "Optimised 3D ArUco Detection",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    picam2.stop()
    cv2.destroyAllWindows()
