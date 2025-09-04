import time
import logging

class P300Manager:
    """
    Manages the blinking of rectangles and checking the p300_queue from the P300 model process.
    It doesn't care about the rectangle positions, but the rectangle objects passed as rec_ids.
    """
    def __init__(self, conf):
        self.enable_blink = False
        self.conf = conf

    def start(self, canvas, rec_ids, conf):
        self.canvas = canvas
        self.rec_ids = rec_ids
        self.conf = conf
        self.enable_blink = True
        self.count = 0

        if len(rec_ids) < 1:
            # logging.error("The number of rectangles are under 1; invalid")
            return

        # print("test")
    
        while True:
            self.rec_id = self.count % len(self.rec_ids)
            self._blink(self.rec_ids[self.rec_id])
            if not self.enable_blink:
                return
            # time.sleep(self.conf.P300.rec_stim_interval)
            self.count += 1

    def _blink(self, rec_id):
        start = time.monotonic()
        while time.monotonic() - start < self.conf.P300.rec_stim_duration:
            self.canvas.itemconfig(rec_id, fill=self.conf.P300.rec_stim_color)
            self.canvas.update_idletasks()
            # time.sleep(self.conf.P300.rec_blink_speed)
            self.canvas.itemconfig(rec_id, fill=self.conf.P300.rec_basic_color)
            self.canvas.update_idletasks()
            # time.sleep(self.conf.P300.rec_blink_speed)
            if not self.enable_blink:
                return
        self.enable_blink = False
    
    def stop(self):
        if self.enable_blink:
            self.enable_blink = False
        else:
            # logging.error("enable_blink is already false, but stop function is called")
            return

class MIManager:
    """
    Manages the MI model process.
    """
    def __init__(self):
        pass