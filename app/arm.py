from app.robot_arm.src.robotControl.robotController import robotController
import cv2
from app.robot_arm.src.markerTracking import tagPositioner as tags
from app.robot_arm.src.marker import Marker
import time

'''
    this class abstracts the control of the AURA project's robot arm and computer vision pipeline
    for in-depth information about the arm and its system please visit: https://github.com/ion206/RobotArm
'''

# -- Constants -- 
CAMERA_RUNTIME = 6.0 #(seconds) how long the camera runs and collects data for when update is called
CAMERA_INPUT = 0 #Camera device to run for openCV

class ArmController:

    master = False #Tells the system to start GUI visulizations - running arm.py will set this to True
    cap = cv2.VideoCapture(CAMERA_INPUT) #Change from 0->X to switch camera inputs
    currPos = [192.5,150.3,100] #World coords , also starting pos

    RC = None
   
    #currently only has support for markers positioning not marker rotations
    # 4 Possible Markers available - ID indexed from 0 to 3
    markerList = [Marker(0, [0,0], [0,0,0]), Marker(1, [0,0], [0,0,0]), Marker(2, [0,0], [0,0,0]), Marker(3, [0,0], [0,0,0])]
    #Support for 2 deposit Zones indexed by their IDs (4 & 11)
    deposit = {4: [-1,-1], 11: [-1,-1]}
   
    def __init__(self):
        # print("Initializing Robot Arm")
        self.RC = robotController()
        self.RC.reset()
        self._update_markers()
        self.drop()
        self.currPos = self.RC.currPos

    def _get_position(self):
        #Return the xyz coordinates the arm is pointed towards as array[]
        if self.RC:
            return self.RC.currPos.copy()
        else:
            return ("RC has not initialized, cannot get current position")
   
    def _get_arm_angles(self):
        #Returns the current arm joint angles as an array[]
        if self.RC:
            return self.RC.values
        else:
            return ("RC has not initialized, cannot get arm angles")

    def _update_markers(self):
        '''
        updates all marker and deposit positions based upon camera and homography input data
        '''
        findObject = True
        self.reset_arm()
        start_time = time.time()
                
        foundmarkers = set()

        #Camera runs for 6 seconds and collect as much qr code data as possible
        while findObject and (time.time() - start_time) < CAMERA_RUNTIME:
            if self.cap.isOpened():
                ret, frame = self.cap.read()
                #BLOCKING
                #this is marked with #BLOCKING becuase this while loop will only end once the markers have been set, blocking the normal loop
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    findObject = False
                if ret:
                    markers = tags.getpos(frame) 
                    # markers now are object positions: [obj0, obj1, obj2, obj3]
                    for idx in range(min(4, len(markers))):
                        x, y = markers[idx][0], markers[idx][1]
                        if x > 0 and y > 0:
                            self.markerList[idx].updatePos([x, y])
                            foundmarkers.add(idx)
                            
                    # capture deposit markers if present at indices 4 and 5
                    if len(markers) >= 5:
                        dx, dy = markers[4][0], markers[4][1]
                        if dx > 0 and dy > 0:
                            self.deposit[4] = [dx, dy]
                            foundmarkers.add(4)
                    if len(markers) >= 6:
                        ex, ey = markers[5][0], markers[5][1]
                        if ex > 0 and ey > 0:
                            self.deposit[11] = [ex, ey]
                            foundmarkers.add(5)
                    # print("Found: ", foundmarkers, end="\r")
                if self.master:
                    cv2.imshow('Aruco Pose Estimation', frame)
        # print("\n")
        return True #Successfully Found the markers and updated their positions

    def _convert_to_arm_frame(self, coords):
        return [coords[0]-182.5, coords[1]-50.2, coords[2]-40]

    def go_to_position(self, coords: list = None, markerID: int = None):
        if coords == None:
            coords = [self.markerList[markerID].x, self.markerList[markerID].y, 0]
        coords[2] += 60
        #coords needs to be adjusted to reference the robot's local plane before calling goToPos
        currPos = self._get_position()
        currPos[2] += 100
        self.RC.goToPos(self._convert_to_arm_frame(currPos), False, master=self.master)
        time.sleep(0.5)
        data = self.RC.goToPos(self._convert_to_arm_frame(coords), True, master=self.master)
        self.currPos = coords.copy()
        strdata = (str(data[0]) + ", " + str(data[1]) + ", " + str(data[2]) + str(data[3]) + ", " + str(data[4]) + ", ")

    def go_to_deposit(self, deposit_id: int):
        if deposit_id not in self.deposit:
            # print("Invalid deposit id. Use 4 or 11.")
            return
        pos = self.deposit[deposit_id]
        if pos[0] <= 0 or pos[1] <= 0:
            # print(f"Deposit {deposit_id} position not available yet.")
            return
        self.go_to_position(coords=[pos[0], pos[1], 0])

    def pick(self):
        # print("OPENING CLAW")
        self.RC.openClaw()
        #BLOCKING
        time.sleep(1)
        #currPos = self._get_position()
        # print( self.currPos)
        self.currPos[2] -= 50
        self.RC.goToPos(self._convert_to_arm_frame(self.currPos), False, master=self.master)
        #BLOCKING
        time.sleep(1)
        self.RC.closeClaw()
        #BLOCKING
        time.sleep(1)
        self.currPos[2] += 50
        self.RC.goToPos(self._convert_to_arm_frame(self.currPos), False, master=self.master)

   
    def drop(self):
        self.currPos[2] -= 50
        self.RC.goToPos(self._convert_to_arm_frame(self.currPos), False, master=self.master)
        #BLOCKING
        time.sleep(1)
        self.RC.openClaw()
        #BLOCKING
        time.sleep(1)
        self.currPos[2] += 50
        self.RC.goToPos(self._convert_to_arm_frame(self.currPos), False,  master=self.master)

    def reset_arm(self):
        self.RC.openClaw()
        self.RC.reset()

    def _release_servos(self):
        self.RC.reset()
        time.sleep(1)
        self.RC.release()

    def close(self):
        self.RC.reset()
        self.RC.release()
        self.RC.close()   

    
if __name__ == "__main__":
    #RUN THIS SCRIPT DIRECTLY TO OPEN A TESTBED FOR ALL THIS CLASS'S
    arm = ArmController()
    arm.master = True
    # print("=== Arm Controller Class Testbed ===")
    # print("Available commands:")
    # print("1. go <x> <y> <z> - Move to coordinates")
    # print("2. marker <id> - Move to marker position (0-3, where 3 = obj3)")
    # print("2b. deposit <4|11> - Move to deposit marker 4 or 11")
    # print("3. pick - Close claw")
    # print("4. drop - Open claw")
    # print("5. reset - Reset arm position")
    # print("6. release - Release servos")
    # print("7. update - Update marker positions")
    # print("8. status - Show current status")
    # print("9. markers - Show tracked object marker positions (0..3)")
    # print("10. deposits - Show deposit marker positions (4,11)")
    # print("11. quit - Exit")
    # print("========================")
    
    while True:
        try:
            command = input("\nEnter command: ").strip().lower().split()
            
            if not command:
                continue
                
            if command[0] == "quit" or command[0] == "exit":
                # print("Closing arm controller...")
                arm.reset_arm()
                time.sleep(1)
                arm.close()
                break
                
            elif command[0] == "go" and len(command) == 4:
                try:
                    x, y, z = float(command[1]), float(command[2]), float(command[3])
                    arm.go_to_position(coords=[x, y, z])
                except ValueError:
                    pass
                    # print("Error: x, y, z must be numbers")
                    
            elif command[0] == "marker" and len(command) == 2:
                try:
                    marker_id = int(command[1])
                    if 0 <= marker_id <= 3:
                        arm.go_to_position(markerID=marker_id)
                    else:
                        pass
                        # print("Error: marker ID must be 0, 1, 2, or 3")
                except ValueError:
                    pass
                    # print("Error: marker ID must be a number")
            elif command[0] == "deposit" and len(command) == 2:
                try:
                    dep_id = int(command[1])
                    if dep_id in (4, 11):
                        arm.go_to_deposit(dep_id)
                    else:
                        pass
                        # print("Error: deposit id must be 4 or 11")
                except ValueError:
                    pass
                    # print("Error: deposit id must be a number")
            elif command[0] == "markers":
                for i, m in enumerate(arm.markerList):
                    pass
                    # print(f"marker[{i}] -> [{m.x}, {m.y}]")
            elif command[0] == "deposits":
                for k in (4,11):
                    v = arm.deposit.get(k, [-1,-1])
                    # print(f"deposit[{k}] -> {v}")
                    
            elif command[0] == "pick":
                arm.pick()
                # print("Claw closed")
                
            elif command[0] == "drop":
                arm.drop()
                # print("Claw opened")
                
            elif command[0] == "reset":
                arm.reset_arm()
                # print("Arm reset to home position")
                
            elif command[0] == "release":
                arm._release_servos()
                # print("Servos released")
                
            elif command[0] == "update":
                # print("Updating marker positions...")
                arm._update_markers()
                # print("Markers updated")
                
            elif command[0] == "status":
                pos = arm._get_position()
                angles = arm._get_arm_angles()
                # print(f"Current position: {pos}")
                # print(f"Current angles: {angles}")
                
            else:
                pass
                # print("Unknown command. Type 'help' for available commands.")
                
        except KeyboardInterrupt:
            # print("\n\nInterrupted by user. Closing...")
            arm.close()
            break
        except Exception as e:
            pass
            # print(f"Error: {e}")
            # print("Type 'help' for available commands.")
