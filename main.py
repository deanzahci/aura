import socket
from RobotArm.src.robotControl.robotController import robotController


RC = robotController()

host, port = "127.0.0.1", 25001

data = [0,0,0]
pos = [0,0,0]

# SOCK_STREAM means TCP socket
RC.initUnity(host, port)

while True:
    # Connect to the server and send the data
    pos[0] = int(input("Enter X: "))
    pos[1] = int(input("Enter Y: "))
    pos[2] = int(input("Enter Z: "))

    print("Pos: ", pos)
    data = RC.goToPos(pos, True)
    strdata = (str(data[0]) + ", " + str(data[1]) + ", " + str(data[2]) + str(data[3]) + ", " + str(data[4]) + ", ")
    