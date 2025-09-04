
from robotControl.robotController import robotController as RC
import robotControl.robotController as RCmod

# Initialize the robot controller
# print(f"Using serial port: {getattr(RCmod, 'port', 'unknown')} @ {getattr(RCmod, 'baud_rate', 'unknown')} baud")
rc = RC()
# print(f"Arduino connected: {rc.arduino}")
# values: [base, shoulder, elbow, wrist, claw, aux]
values = [150, 90, 0, 90, 90, 90]
rc.values = values.copy()
rc.updateArm()
while True:
    servo = input("Enter Servo #: ")
    angle = input("Enter requested angle: ")
    if (servo == "q" or angle == "q"):
        break
    values[int(servo)] = int(angle)
    rc.values = values.copy()
    # print(rc.values)
    resp = rc.updateArm()
    # print(f"Arduino echo: {resp}")

# Close the connection
if hasattr(rc, 'ser') and rc.ser:
    rc.ser.close()
