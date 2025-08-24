
from robotControl.robotController import robotController as RC

# Initialize the robot controller
rc = RC()
values = [150,90, 0 ,90,90]
rc.updateArm()
while True:
    servo = input("Enter Servo #: ")
    angle = input("Enter requested angle: ")
    if (servo == "q" or angle == "q"):
        break
    values[int(servo)] = int(angle)
    print(values)
    print(rc.updateArm())

# Close the connection
if hasattr(rc, 'ser') and rc.ser:
    rc.ser.close()
