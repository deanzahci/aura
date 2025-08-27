import time
import logging

class P300BlinkManager:
    """
    Manages the blinking of rectangles and checking the p300_queue from the P300 model process.
    It doesn't care about the rectangle positions, but the rectangle objects passed as rec_ids.
    """
    def __init__(self, parent, rec_ids):
        self.rec_ids = rec_ids
        self.parent = parent

    def variables(self, parent):
        """
        All variables for blinking and canvas.
        """
        self.canvas_bg = "gray"
        self.rec_basic_color = "white"
        self.rec_stim_color = "blue"
        self.rec_stim_duration = 5 # seconds
        self.rec_stim_interval = 5 # seconds
        self.rec_blink_speed = 0.05 # seconds
        self.rec_width = parent.width // 5
        self.rec_height = parent.height // 5
        self.rec_gap = parent.width * 0.04

    def start(self):
        rec_ids_num = len(rec_ids)
        if rec_ids_num < 1:
            logging.error("The number of rectangles are under 1; invalid")
            return
        count = 0
        while True:
            rec_id = count % rec_ids_num
            self._blink(rec_ids[rec_id])
            if not self.enable_blink:
                return
            time.sleep(self.rec_stim_interval)
            count += 1

    def _blink(self):
        start = time.monotonic()
        while time.monotonic() - start < self.rec_stim_duration:
            self.canvas.itemconfig(rec_id, fill=self.rec_stim_color)
            self.canvas.update_idletasks()
            time.sleep(self.rec_blink_speed)
            self.canvas.itemconfig(rec_id, fill=self.rec_basic_color)
            self.canvas.update_idletasks()
            time.sleep(self.rec_blink_speed)
            if not self.enable_blink:
                return
    
    def stop(self):
        if self.enable_blink:
            self.enable_blink = False
        else:
            logging.error("enable_blink is already false, but stop function is called")
            return