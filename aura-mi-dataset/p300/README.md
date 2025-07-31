# P300 Dataset

The numbers in the file names are corresponding to the number of the subject. There are two types of files; openbci-num.csv is an actual eeg data file, and p300-num.csv is the file recorded at the same time, but it contains the P300 event markers. Both types of files have UNIX timestamps, so convert them to match each other to process and train from the data. OpenBCI Cyton is used, but with Daisy module, so the sampling rate is maybe 125hz.

## Nodes

Pz, Cz, POz, PO3, PO4, O1, O2
[9, 2, 10, 11, 12, 13, 14]

## Format

You can check the actual data collection script file for details. Each file is for around 150 seconds, and the timing of the blinking is random between 5 to 20 seconds. Those event markers are in the p300-num.csv file.
