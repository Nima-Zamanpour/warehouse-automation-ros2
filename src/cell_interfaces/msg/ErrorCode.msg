# What went wrong. All actions of the cell use the same codes.
uint8 NONE=0
uint8 INVALID_GOAL=1    # unknown name or frame, or the gripper is in the wrong state
uint8 NO_PATH=2         # the goal can be sent again: a bin that was not taken out is still in its slot
uint8 MOTION_FAILED=3
uint8 NO_CONTACT=4      # there was nothing where the bin or cube should be
uint8 LOST=5            # the bin or cube fell off
uint8 NO_CUBE=6         # the camera sees no cube
uint8 NO_PICTURE=7      # the camera does not answer
uint8 TIMEOUT=8         # no bin arrived, or it is stuck
uint8 FULL=9            # there is no space left on the conveyor or in the shelf
uint8 NO_BIN=10         # no bin has arrived at the end of the lanes
uint8 NO_SHELF=11       # the camera sees no shelf
uint8 BLOCKED=12        # an arm stands above the bin and cannot move away
uint8 value
string message
