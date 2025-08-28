<<<<<<< Updated upstream
import time
=======
>>>>>>> Stashed changes
import tkinter as tk
from tkinter import ttk
import time
from multiprocessing import Process, Queue

<<<<<<< Updated upstream
from arm import ArmController
# from app.blink import P300BlinkManager
=======
# CommentOutArm
# from app.arm import ArmController
from app.blink import P300Manager
from app.config import Config
>>>>>>> Stashed changes

class App(tk.Tk):
    """
    Main application class for Aura GUI using P300 ML model.
    """
<<<<<<< Updated upstream
    # def __init__(self, arm: ArmController, blink: P300BlinkManager):
    def __init__(self, arm: ArmController):
        super().__init__()
        self.arm = arm
        # self.blink = blink

        # Basic window settings
        self.title("Aura")
        self.width = 750
        self.height = self.width
        self.geometry(f"{self.width}x{self.height}")
        self.resizable(False, False)
=======
    def __init__(self, blink: P300Manager, conf: Config):
        super().__init__()
        # self.arm = arm
        self.blink = blink
        self.conf = conf
        self.title(self.conf.Tk.title)
        self.geometry(self.conf.Tk.geometry)
        self.resizable(*self.conf.Tk.resizable)
>>>>>>> Stashed changes

        self.is_initial = True
        self.pages_cache = {}

        self.update_page(PageStart)

    def update_page(self, page_class):
        self.clear_widgets()
        page = self.pages_cache.get(page_class)
        if page is None:
            page = page_class(self) # Create a new page instance
            page.grid(row=0, column=0, sticky="nsew")
            self.pages_cache[page_class] = page # Cache the page instance
        page.tkraise() # Raise the frame to the top
    
    def clear_widgets(self):
        for widget in self.winfo_children():
            widget.destroy()

class PageStart(ttk.Frame):
    """
    Initial page to select whether to start the application or not.
    """
    def __init__(self, parent):
        super().__init__(parent)
        self.blink = parent.blink
        self.conf = parent.conf

        title = "Welcome to Aura" if parent.is_initial else "Try Aura again?"
        ttk.Label(self, text=title, anchor="center", font=self.conf.Tk.heading_font).grid(row=0, column=0, columnspan=2, padx=10, pady=10, sticky="ew")
        ttk.Label(self, text="Focus on the object you want to choose", anchor="center").grid(row=1, column=0, padx=10, pady=10, sticky="ew")
<<<<<<< Updated upstream
        self.place_rectangles(parent)
        # TODO: start P300BlinkManager
    
    def place_rectangles(self, parent):
        # Canvas base for rectangles
        self.canvas = tk.Canvas(self, width=parent.width, height=parent.height - 20, bg="gray")
        self.canvas.grid(row=2, column=0, sticky="nsew")

        # Place rectangles in the canvas
        # rec_1 = self.canvas.create_rectangle(rec_gap, rec_gap, rec_width + rec_gap, rec_height + rec_gap, fill=self.rec_basic_color)
        # rec_2 = self.canvas.create_rectangle(rec_width * 4 - rec_gap, rec_gap, rec_width * 5 - rec_gap, rec_height + rec_gap, fill=self.rec_basic_color)
        # self.rec_ids = [rec_1, rec_2]
=======
        self.place_rectangles()
        # TODO: start P300Manager
    
    def place_rectangles(self):
        self.canvas = tk.Canvas(self, width=self.conf.P300.width, height=self.conf.P300.height, bg=self.conf.P300.canvas_bg)
        self.canvas.grid(row=2, column=0, sticky="nsew")
        rec_1 = self.canvas.create_rectangle(self.conf.P300.rec_gap, self.conf.P300.rec_gap, self.conf.P300.rec_width + self.conf.P300.rec_gap, self.conf.P300.rec_height + self.conf.P300.rec_gap, fill=self.conf.P300.rec_basic_color)
        rec_2 = self.canvas.create_rectangle(self.conf.P300.rec_width * 4 - self.conf.P300.rec_gap, self.conf.P300.rec_height * 4 - self.conf.P300.rec_gap, self.conf.P300.rec_width * 5 - self.conf.P300.rec_gap, self.conf.P300.rec_height * 5 - self.conf.P300.rec_gap, fill=self.conf.P300.rec_basic_color)
        self.rec_ids = [rec_1, rec_2]
>>>>>>> Stashed changes

class PageSelect(ttk.Frame):
    """
    Page to select from four objects.
    """
    def __init__(self, parent):
        super().__init__(parent)
        self.blink = parent.blink
        self.conf = parent.conf

        ttk.Label(self, text="Select an Object", anchor="center", font=self.conf.Tk.heading_font).grid(row=0, column=0, padx=10, pady=10, sticky="ew")
        ttk.Label(self, text="Focus on the object you want to pick up", anchor="center").grid(row=1, column=0, padx=10, pady=10, sticky="ew")
<<<<<<< Updated upstream
        self.place_rectangles(parent)
        # TODO: start P300BlinkManager

    def place_rectangles(self, parent):
        # Canvas base for rectangles
        self.canvas = tk.Canvas(self, width=parent.width, height=parent.height, bg=canvas_bg)
        self.canvas.grid(row=2, column=0, sticky="nsew")

        # Place rectangles in the canvas
        # rec_1 = self.canvas.create_rectangle(rec_gap, rec_gap, rec_width + rec_gap, rec_height + rec_gap, fill=self.rec_basic_color)
        # rec_2 = self.canvas.create_rectangle(rec_width * 4 - rec_gap, rec_gap, rec_width * 5 - rec_gap, rec_height + rec_gap, fill=self.rec_basic_color)
        # rec_3 = self.canvas.create_rectangle(rec_gap, rec_height * 4 - rec_gap, rec_width + rec_gap, rec_height * 5 - rec_gap, fill=self.rec_basic_color)
        # rec_4 = self.canvas.create_rectangle(rec_width * 4 - rec_gap, rec_height * 4 - rec_gap, rec_width * 5 - rec_gap, rec_height * 5 - rec_gap, fill=self.rec_basic_color)
        # self.rec_ids = [rec_1, rec_2, rec_3, rec_4]
=======
        self.place_rectangles()
        # TODO: start P300Manager

    def place_rectangles(self):
        self.canvas = tk.Canvas(self, width=self.conf.P300.width, height=self.conf.P300.height, bg=self.conf.P300.canvas_bg)
        self.canvas.grid(row=2, column=0, sticky="nsew")
        rec_1 = self.canvas.create_rectangle(self.conf.P300.rec_gap, self.conf.P300.rec_gap, self.conf.P300.rec_width + self.conf.P300.rec_gap, self.conf.P300.rec_height + self.conf.P300.rec_gap, fill=self.conf.P300.rec_basic_color)
        rec_2 = self.canvas.create_rectangle(self.conf.P300.rec_width * 4 - self.conf.P300.rec_gap, self.conf.P300.rec_gap, self.conf.P300.rec_width * 5 - self.conf.P300.rec_gap, self.conf.P300.rec_height + self.conf.P300.rec_gap, fill=self.conf.P300.rec_basic_color)
        rec_3 = self.canvas.create_rectangle(self.conf.P300.rec_gap, self.conf.P300.rec_height * 4 - self.conf.P300.rec_gap, self.conf.P300.rec_width + self.conf.P300.rec_gap, self.conf.P300.rec_height * 5 - self.conf.P300.rec_gap, fill=self.conf.P300.rec_basic_color)
        rec_4 = self.canvas.create_rectangle(self.conf.P300.rec_width * 4 - self.conf.P300.rec_gap, self.conf.P300.rec_height * 4 - self.conf.P300.rec_gap, self.conf.P300.rec_width * 5 - self.conf.P300.rec_gap, self.conf.P300.rec_height * 5 - self.conf.P300.rec_gap, fill=self.conf.P300.rec_basic_color)
        self.rec_ids = [rec_1, rec_2, rec_3, rec_4]
>>>>>>> Stashed changes

class PageMove(ttk.Frame):
    """
    Page to pick up and release an object.
    """
    def __init__(self, parent):
        super().__init__(parent)
<<<<<<< Updated upstream
        self.pick_up_or_release(False, parent)
        self.pick_up_or_release(True, parent)
=======
        self.parent = parent
        self.conf = parent.conf
        self.pick_up_or_release(False)
        self.pick_up_or_release(True)
>>>>>>> Stashed changes
        parent.update_page(PageFinish)

    def pick_up_or_release(self, is_picked_up):
        title = "Pick up" if not is_picked_up else "Release"
<<<<<<< Updated upstream
        ttk.Label(self, text=title, anchor="center", font=("Arial", 18, "bold")).grid(row=0, column=0, padx=10, pady=10, sticky="ew")
=======
        ttk.Label(self, text=title, anchor="center", font=self.conf.Tk.heading_font).grid(row=0, column=0, padx=10, pady=10, sticky="ew")
>>>>>>> Stashed changes
        ttk.Label(self, text="Imagine open and close your right hand", anchor="center").grid(row=1, column=0, padx=10, pady=10, sticky="ew")
        self.detect_mi()
        self.parent.clear_widgets()
        ttk.Label(self, text="Arm is moving", anchor="center").grid(row=0, column=0, padx=10, pady=10, sticky="ew")
<<<<<<< Updated upstream
        arm.pick() if not is_picked_up else arm.drop()
        if not is_picked_up:
            arm.go_to_deposit(parent.destination_id)
=======
        # CommentOutArm
        # arm.pick() if not is_picked_up else arm.drop()
        # CommentOutArm
        # arm.goToDeposit(parent.destination_id) if not is_picked_up
>>>>>>> Stashed changes
    
    def detect_mi(self):
        pass
        # TODO: run MI detection model here and wait to return until MI is detected

class PageFinish(ttk.Frame):
    """
    Final page to ask if the user wants to continue or exit.
    """
    def __init__(self, parent):
        super().__init__(parent)
        self.conf = parent.conf

        ttk.Label(self, text="Actions completed!", anchor="center", font=self.conf.Tk.heading_font).grid(row=0, column=0, columnspan=2, padx=10, pady=10, sticky="ew")
        parent.is_initial = False
<<<<<<< Updated upstream
        parent.arm.reset_arm()
        root.after(10000, lambda: parent.update_page(PageStart)) # Auto return to init page after 10 seconds

if __name__ == "__main__":
    arm = ArmController()
    # blink = P300BlinkManager()
    # app = App(arm, blink)
    app = App(arm)
=======
        # CommentOutArm
        # parent.arm.resetArm()
        self.after(10000, lambda: parent.update_page(PageStart)) # Auto return to init page after 10 seconds

if __name__ == "__main__":
    # CommentOutArm
    # arm = ArmController()
    blink = P300Manager()
    conf = Config()
    # CommentOutArm
    # app = App(arm, blink)
    app = App(blink, conf)
>>>>>>> Stashed changes
    app.mainloop()
