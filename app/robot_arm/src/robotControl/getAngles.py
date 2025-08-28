import ikpy.chain
import ikpy.utils.plot as plot_utils
from pathlib import Path

import numpy as np
import time
import math 

import matplotlib.pyplot as plt

checkPlot = True

_URDF_PATH = Path(__file__).resolve().with_name("robotArm.urdf")
chain = ikpy.chain.Chain.from_urdf_file(
    str(_URDF_PATH), base_elements=["base_stand"],
    active_links_mask=[False, True, True, True, True, False],
    last_link_vector=[0, 0, -0.11]  # adjust based on claw length
)

# Global figure and axis
fig, ax = None, None

def init_plot(): #Initialize Matplotlib Visualization
    pass
    # global fig, ax
    # if fig is None or ax is None:
    #     fig, ax = plot_utils.init_3d_figure()
    #     fig.set_figheight(9)
    #     fig.set_figwidth(13)
    #     # TEMP
    #     # plt.ion()
    #     # plt.show()

def getAngs(target_position):
    """
    Get inverse kinematics angles for target position.
    Properly handles negative X coordinates by using coordinate transformation.
    """
    original_position = target_position.copy()
    
    # Check if we need to handle negative X
    if target_position[0] < 0:
        # Transform to positive X space for IKPy
        # This is equivalent to rotating the robot base 180 degrees
        target_position[0] = abs(target_position[0])
        
        # Solve IK in the transformed space
        ik = chain.inverse_kinematics(target_position, target_orientation = [0, 0, 1], orientation_mode="Z")
        angs = list(map(lambda r:math.degrees(r),ik.tolist()))
        
        # Transform the angles back to the original coordinate system
        # Base rotation needs 180 degree offset
        angs[1] = (angs[1] + 180) % 360
        
        # Ensure angles are within valid ranges
        angs = [int(angs[2]), int(angs[3]), int(angs[4]), int(angs[1]), 90]
        
        #print(f"Negative X detected. Original: {original_position}, Transformed: {target_position}")
        #print(f"Transformed Angles: {angs}")
        
    else:
        # Normal case - positive X
        ik = chain.inverse_kinematics(target_position, target_orientation = [0, 0, 1], orientation_mode="Z")
        angs = list(map(lambda r:math.degrees(r),ik.tolist()))
        angs = [int(angs[2]), int(angs[3]), int(angs[4]), int(angs[1]), 90]
        #print("Angles: ", angs)
    
    if(checkPlot):
        forwardKinematics(original_position, ik)
    
    return angs

def forwardKinematics(target_position, ik):
    #Allows for double checking of Arm Values and matplot visualization
    global ax
    computed_position = chain.forward_kinematics(ik)
    #print("Computed position: %s, original position : %s" % (computed_position[:3, 3], target_position))
    #print("Joint angles (deg):", [round(math.degrees(a), 2) for a in ik])
    ax.clear()  # Clear previous frame
    chain.plot(ik, ax, target=target_position)
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-0.5, 0.5)
    ax.set_zlim(0, 0.6)

    # TEMP
    # plt.draw()
    # plt.pause(0.001)  # Allow GUI event loop to update







    