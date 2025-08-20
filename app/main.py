import webbrowser
import multiprocessing as mp

import time
import tkinter as tk
from tkinter import ttk

from logic import Logic

class App(tk.Tk):
    def __init__(self, logic):
        super().__init__()
        self.logic = logic
        self.title("Aura")
        self.width = 750
        self.height = self.width
        self.geometry(f"{self.width}x{self.height}")
        self.resizable(False, False)
        self.pages_cache = {}
        self.mode_simple:bool = False
        self.update_page(PageInit)

        self.grid_rowconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(2, weight=1)

    def update_page(self, page_class):
        page = self.pages_cache.get(page_class)
        if page is None:
            page = page_class(self, self.logic)
            page.grid(row=1, column=1, sticky="nsew")
            self.pages_cache[page_class] = page
        page.tkraise() # Raise the frame to the top

class PageInit(ttk.Frame):
    def __init__(self, parent, logic):
        super().__init__(parent)
        ttk.Label(self, text="Welcome to Aura", anchor="center", font=("Arial", 18, "bold")).grid(row=0, column=0, columnspan=2, padx=10, pady=10, sticky="ew")
        ttk.Button(self, text="Start", command=lambda:parent.update_page(PageSelect)).grid(row=1, column=0, padx=10, pady=10, sticky="ew")
        ttk.Button(self, text="GitHub", command=self.open_github).grid(row=1, column=1, padx=10, pady=10, sticky="ew")

    def open_github(self):
        webbrowser.open("https://github.com/deanzahci/aura")

class PageSelect(ttk.Frame):
    def __init__(self, parent, logic):
        super().__init__(parent)

        # Canvas base for rectangles
        self.canvas = tk.Canvas(self, width=parent.width, height=parent.height, bg="gray")
        self.canvas.grid(row=0, column=0, sticky="nsew")

        # Variables
        self.rec_basic_color = "white"
        self.rec_stim_color = "blue"
        self.rec_stim_duration = 5 # seconds
        self.rec_stim_interval = 5 # seconds
        self.rec_blink_speed = 0.05 # seconds
        rec_width = parent.width // 5
        rec_height = parent.height // 5
        rec_gap = parent.width * 0.04

        # Place rectangles in the canvas
        self.rec_1 = self.canvas.create_rectangle(rec_gap, rec_gap, rec_width + rec_gap, rec_height + rec_gap, fill=self.rec_basic_color)
        self.rec_2 = self.canvas.create_rectangle(rec_width * 4 - rec_gap, rec_gap, rec_width * 5 - rec_gap, rec_height + rec_gap, fill=self.rec_basic_color)
        self.rec_3 = self.canvas.create_rectangle(rec_gap, rec_height * 4 - rec_gap, rec_width + rec_gap, rec_height * 5 - rec_gap, fill=self.rec_basic_color)
        self.rec_4 = self.canvas.create_rectangle(rec_width * 4 - rec_gap, rec_height * 4 - rec_gap, rec_width * 5 - rec_gap, rec_height * 5 - rec_gap, fill=self.rec_basic_color)

        self.enable_blink = True
        self.after(1, self.start_blink) # To make sure the rectangles are drawn before starting the blink


    def start_blink(self):
        rec_ids = [self.rec_1, self.rec_2, self.rec_3, self.rec_4]
        count = 0
        while True:
            rec_id = count % 4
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

    def stop_blink(self):
        self.enable_blink = False

class PageMoveObject(ttk.Frame):
    def __init__(self, parent, logic):
        super().__init__(parent)
        pass

class PageGrabReleaseObject(ttk.Frame):
    def __init__(self, parent, logic):
        super().__init__(parent)
        pass

class PageFinish(ttk.Frame):
    def __init__(self, parent, logic):
        super().__init__(parent)
        pass

if __name__ == "__main__":
    logic = Logic()
    app = App(logic)
    app.mainloop()
