# What is on the conveyor network. The three lists have one entry per zone.
uint8 EMPTY=0
uint8 RECEIVING=1   # a bin is moving in
uint8 OCCUPIED=2    # a bin waits here
uint8 SENDING=3     # the bin is moving on
string[] zones
uint8[] states
string[] colors     # of the bin, empty if it is not known yet
string fault        # empty if everything works
