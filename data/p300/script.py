import tkinter as tk
import time
import csv
import random

# ----------------------
# Settings
TOTAL_DURATION = 150.0       # Total experiment duration (seconds)
MIN_INTERVAL = 5.0           # Minimum interval between stimuli (seconds)
MAX_INTERVAL = 20.0          # Maximum interval between stimuli (seconds)
STIM_DURATION = 5.0          # Stimulus duration (seconds)
BLINK_INTERVAL = 0.05        # Blink interval (seconds)
BTN_NORMAL_COLOR = "white"
BTN_STIM_COLOR = "blue"
SQUARE_SIZE = 80             # Square size
MARGIN = 20                  # Margin from edge

# Log file setup
start_ts = time.time()
filename = f"stim_log_{int(start_ts)}.csv"
log_file = open(filename, "w", newline='')
writer = csv.writer(log_file)
writer.writerow(["timestamp", "event"])  # event: stim_start, stim_end

# GUI initialization
root = tk.Tk()
root.title("P300 Stimulus - Four Squares")
root.geometry("600x600")  # Initial size
root.minsize(400, 400)    # Minimum size

canvas = tk.Canvas(root, bg="gray")
canvas.pack(fill=tk.BOTH, expand=True)

# List of squares and labels
squares = []
labels = []

# Handle window resize
def on_resize(event=None):
    if event and event.widget != canvas:
        return
    canvas_width = canvas.winfo_width()
    canvas_height = canvas.winfo_height()
    # Calculate positions for 4 squares (corners)
    positions = [
        (MARGIN, MARGIN),  # Top-left
        (canvas_width - SQUARE_SIZE - MARGIN, MARGIN),  # Top-right
        (MARGIN, canvas_height - SQUARE_SIZE - MARGIN),  # Bottom-left
        (canvas_width - SQUARE_SIZE - MARGIN, canvas_height - SQUARE_SIZE - MARGIN)  # Bottom-right
    ]
    # Remove existing squares and labels
    for square in squares:
        canvas.delete(square)
    for label in labels:
        canvas.delete(label)
    squares.clear()
    labels.clear()
    # Create new squares and labels
    for i, (x, y) in enumerate(positions):
        square = canvas.create_rectangle(x, y, x + SQUARE_SIZE, y + SQUARE_SIZE, 
                                       fill=BTN_NORMAL_COLOR, outline="black", width=2)
        label = canvas.create_text(x + SQUARE_SIZE//2, y + SQUARE_SIZE//2, 
                                 text=f"S{i+1}", font=("Arial", 16), fill="black")
        squares.append(square)
        labels.append(label)

# Bind resize event
canvas.bind('<Configure>', on_resize)
root.after(100, on_resize)  # Initial draw


# Global state
stimulating = False
blink_state = False
next_call_id = None

# Toggle blinking
def toggle_blink():
    global blink_state, next_call_id
    if not stimulating:
        return
    blink_state = not blink_state
    color = BTN_STIM_COLOR if blink_state else BTN_NORMAL_COLOR
    # Change color of S1 (first square only)
    if len(squares) > 0:
        canvas.itemconfig(squares[0], fill=color)
    # Continue blinking
    next_call_id = root.after(int(BLINK_INTERVAL * 1000), toggle_blink)

# Start stimulus
def start_stimulus():
    global stimulating, next_call_id
    elapsed = time.time() - start_ts
    if elapsed + STIM_DURATION > TOTAL_DURATION:
        end_experiment()
        return
    # Log stimulus start
    ts = time.time()
    writer.writerow([ts, "stim_start"])
    log_file.flush()
    stimulating = True
    # Start blinking
    toggle_blink()
    # Schedule stimulus end
    root.after(int(STIM_DURATION * 1000), end_stimulus)

# End stimulus
def end_stimulus():
    global stimulating, next_call_id
    # Stop blinking
    if next_call_id:
        root.after_cancel(next_call_id)
    # Reset all squares to normal color
    for square in squares:
        canvas.itemconfig(square, fill=BTN_NORMAL_COLOR)
    stimulating = False
    # Log stimulus end
    ts = time.time()
    writer.writerow([ts, "stim_end"])
    log_file.flush()
    schedule_next()

# Schedule next stimulus
def schedule_next():
    delay = random.uniform(MIN_INTERVAL, MAX_INTERVAL)
    root.after(int(delay * 1000), start_stimulus)

# End experiment
def end_experiment():
    log_file.close()
    # print("Experiment finished.")
    root.destroy()

# Initial schedule
initial_delay = random.uniform(MIN_INTERVAL, MAX_INTERVAL)
root.after(int(initial_delay * 1000), start_stimulus)

# Global timer
root.after(int(TOTAL_DURATION * 1000), end_experiment)

# Start GUI
root.mainloop()
