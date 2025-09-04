import tkinter as tk
from tkinter import ttk
from multiprocessing import Process, Queue
import time

from app.arm import ArmController
from app.ml_manager import P300Manager, MIManager
from app.config import Config

class App(tk.Tk):
    """
    Main application class for Aura GUI using P300 ML model.
    """
    def __init__(self, p300: P300Manager, mi: MIManager, arm: ArmController, conf: Config):
        super().__init__()
        self.arm = arm
        self.p300 = p300
        self.conf = conf
        
        self.title(self.conf.Tk.title)
        self.geometry(self.conf.Tk.geometry)
        self.resizable(*self.conf.Tk.resizable)
        self.is_initial = True
        self.pages_cache = {}

        self.update_page(PageStart)

    def update_page(self, to_page):
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

        for widget in self.winfo_children():
            widget.destroy()
        self.update() # Ensure all widgets are destroyed before creating new ones
        # Using update() is a final resort.

        page = to_page(self) # Create a new page instance and at the same time their __init__ will be loaded
        page.grid(row=0, column=0, sticky="nsew")
        page.tkraise() # Raise the frame to the top
    
class PageStart(ttk.Frame):
    """
    Initial page to select whether to start the application or not.
    """
    def __init__(self, parent):
        super().__init__(parent)
        self.p300 = parent.p300
        self.conf = parent.conf
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self.rowconfigure(2, weight=1)

        title = "Welcome to Aura" if parent.is_initial else "Try Aura again?"
        text1 = ttk.Label(self, text=title, anchor="center", font=self.conf.Tk.heading_font)
        text1.grid(row=0, column=0, padx=10, pady=10, sticky="ew")
        text2 = ttk.Label(self, text="Focus on the object you want to choose", anchor="center")
        text2.grid(row=1, column=0, padx=10, pady=10, sticky="ew")
        self.place_rectangles()

        # parent.after(3000, lambda: parent.update_page(PageSelect))
        # After needs to be called on App (in this case, parent)
        # because widget (including Frames) will be destroyed in update_page function to free up the memory
    
    def place_rectangles(self):
        self.canvas = tk.Canvas(self, width=self.conf.P300.width, height=self.conf.P300.height, bg=self.conf.P300.canvas_bg)
        self.canvas.grid(row=2, column=0, sticky="nsew")
        rec_1 = self.canvas.create_rectangle(self.conf.P300.rec_gap, self.conf.P300.rec_gap, self.conf.P300.rec_width + self.conf.P300.rec_gap, self.conf.P300.rec_height + self.conf.P300.rec_gap, fill=self.conf.P300.rec_basic_color)
        rec_2 = self.canvas.create_rectangle(self.conf.P300.rec_width * 4 - self.conf.P300.rec_gap, self.conf.P300.rec_height * 4 - self.conf.P300.rec_gap, self.conf.P300.rec_width * 5 - self.conf.P300.rec_gap, self.conf.P300.rec_height * 5 - self.conf.P300.rec_gap, fill=self.conf.P300.rec_basic_color)
        self.rec_ids = [rec_1, rec_2]
        self.p300.start(self.canvas, self.rec_ids, self.conf)

class PageSelect(ttk.Frame):
    """
    Page to select from four objects.
    """
    def __init__(self, parent):
        super().__init__(parent)
        self.p300 = parent.p300
        self.conf = parent.conf
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self.rowconfigure(2, weight=1)

        self.place_rectangles()
        self.object_or_desitination_message(is_object=True)
        self.update_idletasks()
        # TODO: start P300Manager
        self.object_or_desitination_message(is_object=False)
        self.update_idletasks()
        # TODO: start P300Manager
        parent.after(3000, lambda: parent.update_page(PageMove))

    def place_rectangles(self):
        self.canvas = tk.Canvas(self, width=self.conf.P300.width, height=self.conf.P300.height, bg=self.conf.P300.canvas_bg)
        self.canvas.grid(row=2, column=0, sticky="nsew")
        rec_1 = self.canvas.create_rectangle(self.conf.P300.rec_gap, self.conf.P300.rec_gap, self.conf.P300.rec_width + self.conf.P300.rec_gap, self.conf.P300.rec_height + self.conf.P300.rec_gap, fill=self.conf.P300.rec_basic_color)
        rec_2 = self.canvas.create_rectangle(self.conf.P300.rec_width * 4 - self.conf.P300.rec_gap, self.conf.P300.rec_gap, self.conf.P300.rec_width * 5 - self.conf.P300.rec_gap, self.conf.P300.rec_height + self.conf.P300.rec_gap, fill=self.conf.P300.rec_basic_color)
        rec_3 = self.canvas.create_rectangle(self.conf.P300.rec_gap, self.conf.P300.rec_height * 4 - self.conf.P300.rec_gap, self.conf.P300.rec_width + self.conf.P300.rec_gap, self.conf.P300.rec_height * 5 - self.conf.P300.rec_gap, fill=self.conf.P300.rec_basic_color)
        rec_4 = self.canvas.create_rectangle(self.conf.P300.rec_width * 4 - self.conf.P300.rec_gap, self.conf.P300.rec_height * 4 - self.conf.P300.rec_gap, self.conf.P300.rec_width * 5 - self.conf.P300.rec_gap, self.conf.P300.rec_height * 5 - self.conf.P300.rec_gap, fill=self.conf.P300.rec_basic_color)
        self.rec_ids = [rec_1, rec_2, rec_3, rec_4]
    
    def object_or_desitination_message(self, is_object: bool):
        title = "Select an Object" if is_object else "Select a Destination"
        text1 = ttk.Label(self, text=title, anchor="center", font=self.conf.Tk.heading_font)
        text1.grid(row=0, column=0, padx=10, pady=10, sticky="ew")
        description = "Focus on the object you want to pick up" if is_object else "Focus on the destination where you want to put the object"
        text2 = ttk.Label(self, text=description, anchor="center")
        text2.grid(row=1, column=0, padx=10, pady=10, sticky="ew")

class PageMove(ttk.Frame):
    """
    Page to pick up and release an object.
    """
    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.conf = parent.conf
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        # print(time.time(), "1")
        text1 = ttk.Label(self, text="Arm is Moving", anchor="center", font=self.conf.Tk.heading_font)
        text1.grid(row=0, column=0, padx=10, pady=10, sticky="ew")
        self.update_idletasks()
        # TODO: arm.go_to_position()
        text1.destroy() # Remove the text after arm reaches the position
        self.pick_up_or_release(is_pick_up=True)
        text2 = ttk.Label(self, text="Arm is Moving", anchor="center", font=self.conf.Tk.heading_font)
        text2.grid(row=0, column=0, padx=10, pady=10, sticky="ew")
        self.update_idletasks()
        # TODO: arm.go_to_deposit()
        text2.destroy() # Remove the text after arm reaches the position
        self.pick_up_or_release(is_pick_up=False)
        parent.after(3000, lambda: parent.update_page(PageFinish))

    def pick_up_or_release(self, is_pick_up: bool):
        title = "Pick up" if is_pick_up else "Release"
        text1 = ttk.Label(self, text=title, anchor="center", font=self.conf.Tk.heading_font)
        text1.grid(row=0, column=0, padx=10, pady=10, sticky="ew")
        text2 = ttk.Label(self, text="Imagine open and close your right hand", anchor="center")
        text2.grid(row=1, column=0, padx=10, pady=10, sticky="ew")
        
        self.detect_mi()
        text1.destroy() # Remove the text after MI is detected
        text2.destroy() # Remove the text after MI is detected
        description = "Arm is picking up" if is_pick_up else "Arm is releasing"
        text3 = ttk.Label(self, text=description, anchor="center", font=self.conf.Tk.heading_font)
        text3.grid(row=0, column=0, padx=10, pady=10, sticky="ew")
        self.parent.arm.pick() if is_pick_up else self.parent.arm.drop()

        # text3.destroy() # Remove the text after pick or drop is done
    
    def detect_mi(self):
        pass
        # TODO: run MI detection model here and wait to return until MI is detected

class PageFinish(ttk.Frame):
    """
    Final page to ask if the user wants to continue or exit.
    """
    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.conf = parent.conf
        self.columnconfigure(0, weight=1)

        text1 = ttk.Label(self, text="Actions completed!", anchor="center", font=self.conf.Tk.heading_font)
        text1.grid(row=0, column=0, padx=10, pady=10, sticky="ew")
        parent.is_initial = False
        parent.arm.reset_arm()
        parent.after(3000, lambda: parent.update_page(PageStart)) # Auto return to init page after 10 seconds

if __name__ == "__main__":
    conf = Config()
    arm = ArmController()
    p300 = P300Manager(conf)
    mi = MIManager()

    app = App(arm=arm, p300=p300, mi=mi, conf=conf)
    app.mainloop()

    arm.close() # Close the arm after the app is closed
