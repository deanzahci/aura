import time
import logging

class P300Manager:
    """
    Manages the blinking of rectangles and checking the p300_queue from the P300 model process.
    It doesn't care about the rectangle positions, but the rectangle objects passed as rec_ids.
    """
    def __init__(self):
        pass

    def start(self, canvas, rec_ids):
        self.canvas = canvas
        rec_ids_num = len(rec_ids)
        self.enable_blink = True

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

    def _blink(self, rec_id):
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

class MIManager:
    """
    Manages the MI model process.
    """
    def __init__(self):
        pass