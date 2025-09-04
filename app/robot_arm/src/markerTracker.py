from markerTracking import tagPositioner as tags
from robotControl.robotController import robotController as RC
from robotControl import getAngles as IK
from marker import Marker
import cv2
import math

cap = cv2.VideoCapture(0)
rc = RC()

marker4 = Marker(4, [0,0], [0,0,0])

armVals = [160,40,90,60,0]
zbias = -30

while True:
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            markers = tags.getpos(frame)
            marker4.updatePos(markers)
            # Note: baseAngle method doesn't exist in getAngles, using a simple calculation instead
            armVals[3] = int(math.degrees(math.atan2(marker4.y, marker4.x)) + zbias)
            rc.values = armVals.copy()
            rc.updateArm()

    # print(marker4)
    cv2.imshow('Aruco Pose Estimation', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        if hasattr(rc, 'ser') and rc.ser:
            rc.ser.close()
        cap.release()
        cv2.destroyAllWindows()
        break