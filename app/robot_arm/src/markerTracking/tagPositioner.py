import cv2
import numpy as np
import math

# Camera Calibration Parameters
camera_matrix = np.array([[2227.35615, 0, 951.228987],
                          [0, 4579.19553, 496.488372],
                          [0, 0, 1]], dtype=np.float32)

# Distortion Coefficients
dist_coeffs = np.array([0.12121332,-2.37294524 , 0.06190478 , 0.01709179 , 6.04749432], dtype=np.float32)

# Define marker side length in meters (adjust if needed)
marker_length = 0.047  # 5 cm marker
marker5_6_length = 0.02  # 2 cm markers (for marker 5 and marker 6)

# Define dictionary and detector parameters
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())

# Define 3D marker corner positions relative to marker center
objp = np.array([[-marker_length / 2,  marker_length / 2, 0],
                 [ marker_length / 2,  marker_length / 2, 0],
                 [ marker_length / 2, -marker_length / 2, 0],
                 [-marker_length / 2, -marker_length / 2, 0]], dtype=np.float32)

objp_5_6 = np.array([[-marker5_6_length / 2,  marker5_6_length / 2, 0],
                     [ marker5_6_length / 2,  marker5_6_length / 2, 0],
                     [ marker5_6_length / 2, -marker5_6_length / 2, 0],
                     [-marker5_6_length / 2, -marker5_6_length / 2, 0]], dtype=np.float32)


# Start video capture

def getpos(frame):
    marker0pos, marker0rot = np.array([0,0,0]), np.array([0,0,0])
    marker1pos, marker1rot = np.array([0,0,0]), np.array([0,0,0])
    marker2pos, marker2rot = np.array([0,0,0]), np.array([0,0,0])
    marker3pos, marker3rot = np.array([0,0,0]), np.array([0,0,0])
    # tracked markers for desk mapping
    id_to_cam = {i: np.array([0,0,0]) for i in range(4, 14)}

    # Convert frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect markers
    corners, ids, rejected = detector.detectMarkers(gray)

    if ids is not None:
        # Draw detected markers
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)

        # Estimate pose for each marker
        for i in range(len(ids)):
            mid = int(ids[i][0])
            # Use small marker size for ids 5,6,7,8,9,10,12,13 (NOT 4 or 11 which are 5cm deposits)
            if mid in (5,6,7,8,9,10,12,13):
                objp_used = objp_5_6
            else:
                objp_used = objp
            ret_pnp, rvec, tvec = cv2.solvePnP(objp_used, corners[i].reshape((4, 2)), 
                                            camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if ret_pnp:
                cv2.drawFrameAxes(frame, camera_matrix, dist_coeffs, rvec, tvec, 0.03)
                if mid == 0:
                    marker0pos = tvec.flatten()
                    marker0rot = rvec.flatten()
                elif mid == 1:
                    marker1pos = tvec.flatten()
                    marker1rot = rvec.flatten()
                elif mid == 2:
                    marker2pos = tvec.flatten()
                    marker2rot = rvec.flatten()
                elif mid == 3:
                    marker3pos = tvec.flatten()
                    marker3rot = rvec.flatten()
                elif 4 <= mid <= 13:
                    id_to_cam[mid] = tvec.flatten()

    imagepoints = [
            (marker0pos[0],marker0pos[1]),
            (marker1pos[0],marker1pos[1]),
            (marker2pos[0],marker2pos[1]),
            (marker3pos[0],marker3pos[1])
        ]
    
    #Homography edge April Tag Points
    mappoints = [
        (0,400),
        (0,0),
        (355,0),
        (355,400)
    ]

    # Map camera coords to desk coords for ids 4–13
    desk = {k: (-1,-1) for k in range(4,14)}
    for k in range(4,14):
        cam = id_to_cam[k]
        if cam[0] != 0:
            mapped = map_desk_coordinates(imagepoints, mappoints, [(cam[0], cam[1])])
            desk[k] = (float(mapped[0]), float(mapped[1]))

    # Triangulate object position from a pair of markers
    def triangulate(p1, p2):
        x1, y1 = p1
        x2, y2 = p2
        if x1 <= 0 or x2 <= 0 or y1 <= 0 or y2 <= 0:
            return [-1,-1, -1]
        xFIRST = (x1+x2)/2 - (y2-y1)/2
        xSECOND = (x1+x2)/2 + (y2-y1)/2
        yFIRST = (y1+y2)/2 + (x2-x1)/2
        ySECOND = (y1+y2)/2 - (x2-x1)/2
        base_x, base_y = 182.5, 50.2
        d_first = (xFIRST - base_x) * (xFIRST - base_x) + (yFIRST - base_y) * (yFIRST - base_y)
        d_second = (xSECOND - base_x) * (xSECOND - base_x) + (ySECOND - base_y) * (ySECOND - base_y)
        if d_second < d_first:
            rotation = math.degrees(math.atan2(y1 - ySECOND, x1 - xSECOND))
            return [xSECOND, ySECOND, int(rotation)]
        rotation = math.degrees(math.atan2(y1 - yFIRST, x1 - xFIRST))
        return [xFIRST, yFIRST, int(rotation)]

    # Objects per guidelines
    # (5,6)->obj0, (7,8)->obj1, (9,10)->obj2, (12,13)->obj3
    obj0 = triangulate(desk[5], desk[6])
    obj1 = triangulate(desk[7], desk[8])
    obj2 = triangulate(desk[9], desk[10])
    obj3 = triangulate(desk[12], desk[13])
    # Deposit markers
    dep4 = desk[4]
    dep11 = desk[11]

    return [obj0, obj1, obj2, obj3, dep4, dep11]

def map_desk_coordinates(image_points, desk_points, test_points):
    """
    Compute a homography that maps from image coords -> desk coords.
    Then transform the test_points from image coords -> desk coords.
    """
    # Convert to float32 for OpenCV
    img_pts = np.array(image_points, dtype=np.float32)  # Shape (N,2)
    desk_pts = np.array(desk_points, dtype=np.float32)  # Shape (N,2)
    test_pts = np.array(test_points, dtype=np.float32)  # Shape (M,2)

    # Ensure we have at least 4 corresponding points
    if img_pts.shape != desk_pts.shape or img_pts.shape[0] < 4:
        raise ValueError(f"Mismatch in point shapes or not enough points: "
                         f"image_points={img_pts.shape}, desk_points={desk_pts.shape}")

    # Find the homography
    H, mask = cv2.findHomography(img_pts, desk_pts, cv2.RANSAC, 5.0)
    
    if H is None:
        raise RuntimeError("Homography calculation failed. Check that the points are correct.")

    # Reshape test points properly to (N,1,2)
    test_pts = test_pts.reshape(-1, 1, 2)  # Convert (M,2) -> (M,1,2)

    # Apply the homography
    desk_mapped = cv2.perspectiveTransform(test_pts, H)

    return desk_mapped.squeeze()  # Output as (M,2)
