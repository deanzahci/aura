import serial
import time
import configparser # Config Info
import socket
from pathlib import Path

import math

from . import trapezoidalMotion as trap
from . import getAngles as IK


parser = configparser.ConfigParser()
# config.cfg is located at: app/robot_arm/src/config.cfg ; this file is in app/robot_arm/src/robotControl/
_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.cfg"
parser.read(_CONFIG_PATH)

#This code handles setting robot joint angles and serial communication with the Arduino Uno in the Robot Arm

#Arduino USB Port and baudrate
port = parser['Serial'].get('port')
baud_rate = parser['Serial'].getint('baudrate')
dt = float(parser['Motion'].get('dt'))



class robotController:
    #sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    ser = None
    init = False

    arduino = True

    claw = 0 #Claw is open by default
    currPos = [0, 150, 79]
    # values layout: [base, shoulder, elbow, wrist, claw, aux]
    values = [0,0,0,0,0,90]

    def __init__(self): 
        print("Initilizing Serial with Arduino...")
        try:
            self.ser = serial.Serial(port, baud_rate, timeout=1)
        except:
            print("Error initilizing Arduino .. is it plugged in?")
            print("Running Detached Arduino State")
            self.arduino = False
        #BLOCKING
        time.sleep(2) #Wait two seconds for Arduino to init - this can be removed (its just a good practice)
        IK.init_plot()
        self.init = True
        
    def initUnity(self, host, port):
        #init Unity Python Stream over TCP
        self.sock.connect((host, port))

    def closeClaw(self):
        self.claw = 0
        self.updateArm()
        return self.claw

    def openClaw(self):
        self.claw = 100
        self.updateArm()
        return self.claw

    def updateArm(self):
        if not self.init:
            print("Controller not initialized")
            return
        angle = [0,0,0,0,0,0]
        angle2 = [0,0,0,0,0,0]
        
        angle[0] = int(((135-self.values[0]) * 100/180)+80)
        angle[1] = (180-(180-self.values[1]-25))
        angle[2] = 180 + self.values[2] + 45
        angle[3] = int(self.values[3] * (180/130))
        angle[4] = self.claw
        # Sixth servo passthrough (e.g., wrist rotate/aux); adjust mapping if needed
        angle[5] = int(self.values[5])+90

        
        data = ' '.join(str(a) for a in angle) + '\n' # Create a space-separated string ending with a newline
        encoded = data.encode()
        if(self.arduino):
            self.ser.write(encoded)
        #try:
        #    self.sock.sendall(encoded2)
            #sockresponse = self.sock.recv(1024).decode("utf-8")
            #print(sockresponse)
        #except:
        #    self.initUnity("127.0.0.1", 25001)
        #print("Sent:", data.strip())
        # Read the response from Arduino
        if(self.arduino):
            response = self.ser.readline().decode().strip()
        else:
            response = data

        return response # Returns the response from the Arduino


    def goToPos(self,endPos, endRot, smoothing):
        #Given an end goal position, generate and follows a trapezoidal path from current position
        #note, this function runs in coordinate plane LOCAL to the robot base
        print("Going To: ", endPos)
        if smoothing == True:
            motion = trap.trapXYZ(self.currPos, endPos.copy())
            if motion != 0:
                for pointarr in motion:
                    ik_vals = IK.getAngs([pointarr[0] / 1000, pointarr[1] / 1000, pointarr[2] / 1000])
                    # Preserve 6th servo value, update first five from IK
                    self.values[:5] = ik_vals[:5]
                    self.updateArm()
                    #BE CAREFUL HERE - the time sleep might cause issues with the threading
                    #BLOCKING
                    time.sleep(dt)
        else:
            ik_vals = IK.getAngs([(endPos[0]) / 1000, (endPos[1]) / 1000, (endPos[2])/1000])
            self.values[:5] = ik_vals[:5]
        self.values[5] = self.getClawRot(endPos, endRot)
        self.updateArm()
        self.currPos = endPos.copy()
        #print(self.currPos)
        return self.values

    def reset(self):
        array = parser.get('Arm', 'resetPos')
        arr = [value.strip() for value in array.split(',')]
        ints = list(map(int, arr))
        self.goToPos(ints.copy(),90, False)

    def release(self):
        vals = [0,0,0,0,0,0]
        data = ' '.join(str(v) for v in vals) + '\n' # Create a space-separated string ending with a newline
        if(self.arduino):
            self.ser.write(data.encode())
            response = self.ser.readline().decode().strip()
            #print(response)
        else:
            print("Arduino not connected!")
            print(data)

    def close(self):
        print("Closing Serial")
        if(self.arduino):
            self.ser.close()
        else:
            print("Serial Detached - simulating closing")
        

    def getClawRot(self, targetPos, targetRot):
        robotRot = math.degrees(math.atan(targetPos[1]/targetPos[0]))
        print(robotRot)
        print(robotRot - targetRot)
        return robotRot - targetRot

        



