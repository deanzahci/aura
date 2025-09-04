# prep 1, imagery 4, rest 3

import time

prep = 1
imagery = 4
rest = 3
trials = 50

def main():
    # print("Starting the experiment")
    time.sleep(5)
    for i in range(trials):
        # print("Prepare")
        time.sleep(prep)
        # print("Imagery")
        time.sleep(imagery)
        # print(f"{i + 1}/{trials} completed")
        # print("Rest")
        time.sleep(rest)
    # print("All trials completed.")

if __name__ == "__main__":
    main()
