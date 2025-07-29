The number in the filenames are corespinding each other.
openbci-num.csv is from openbci gui, and it is an actual eeg data file.
p300-num.csv is the file recorded at the same time, but it is a timestamp and registration when the simili was presented.
both of them have UNIX timestamps, so convert them to match each other to process and train from the data.

each file has 7 nodes;
Pz, Cz, POz, PO3, PO4, O1, O2
[9, 2, 10, 11, 12, 13, 14]

each file is for 150 seconds.