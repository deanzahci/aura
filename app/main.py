import tkinter as tk
from tkinter import ttk
import time
from multiprocessing import Process, Queue
import threading
import queue
import logging

from app.arm import ArmController
from app.ml_manager import P300Manager, MIManager
from app.config import Config

class App(tk.Tk):
    """
    Main application class for Aura GUI using P300 ML model.
    """
    def __init__(self, p300: P300Manager, mi: MIManager, arm: ArmController, conf: Config):
        super().__init__()
        # Core components
        self.arm = arm
        self.p300 = p300
        self.mi = mi  # MIManager
        self.conf = conf

        # Window config
        self.title(self.conf.Tk.title)
        self.geometry(self.conf.Tk.geometry)
        self.resizable(*self.conf.Tk.resizable)

        # State
        self.is_initial = True
        self.pages_cache = {}

        # Launch first page
        self.update_page(PageStart)

    def update_page(self, to_page):
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

        # Clear all existing widgets to free memory
        for widget in self.winfo_children():
            widget.destroy()

        page = to_page(self) # Create a new page instance
        page.grid(row=0, column=0, sticky="nsew")
        page.tkraise() # Raise the frame to the top
    
class PageStart(ttk.Frame):
    """
    Initial page to select whether to start the application or not.
    """
    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.p300 = parent.p300
        self.conf = parent.conf
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self.rowconfigure(2, weight=1)

        title = "Welcome to Aura" if parent.is_initial else "Try Aura again?"
        text = ttk.Label(self, text=title, anchor="center", font=self.conf.Tk.heading_font)
        text.grid(row=0, column=0, padx=10, pady=10, sticky="ew")
        text = ttk.Label(self, text="Focus on the object you want to choose", anchor="center")
        text.grid(row=1, column=0, padx=10, pady=10, sticky="ew")
        self.place_rectangles()

        # Create detection queue for P300 model predictions
        self.detection_queue = queue.Queue()
        
        # Start P300 model bridge thread that feeds detections
        self.model_bridge_thread = threading.Thread(target=self._p300_model_bridge, daemon=True)
        self.model_bridge_thread.start()

        # Start P300Manager blinking in a background thread with detection queue
        self.blink_thread = threading.Thread(
            target=self.p300.start, 
            args=(self.canvas, self.rec_ids, self.detection_queue), 
            kwargs={'latency_offset': 0.0, 'tolerance': 5.0, 'confidence_threshold': 0.70},
            daemon=True
        )
        self.blink_thread.start()

        # Start polling to detect when the blink thread finishes and then move to next page
        # Use this Frame's after so callbacks run on the Tk mainloop
        self.after(1000, self.check_blink_thread)

    def check_blink_thread(self):
        """Poll the blink thread; when it finishes, request the App to change page.

        This method re-schedules itself until the background thread is no longer alive.
        """
        try:
            if not self.blink_thread.is_alive():
                print("🔄 PageStart: Blink thread finished! Transitioning to PageSelect...")
                # Schedule the page update on the App instance (parent) shortly after
                self.parent.after(10, lambda: self.parent.update_page(PageSelect))
            else:
                # Keep polling until the thread finishes
                self.after(100, self.check_blink_thread)
        except Exception:
            # If anything goes wrong, try a safe reschedule rather than crashing the UI
            try:
                self.after(200, self.check_blink_thread)
            except Exception:
                pass

    def _p300_model_bridge(self):
        """Bridge thread that simulates P300 model predictions and feeds detection queue.
        
        In real implementation, this would connect to the actual P300 model process
        and forward its predictions to the detection_queue.
        """
        import time
        import random
        
            # Wait for blinking to start
            time.sleep(1.0)
        
        # Simulate P300 detections (in real app, this reads from P300 model process queue)
        while True:
            try:
                # Simulate detection timing - wait random interval
                time.sleep(random.uniform(2.0, 4.0))
                
                # Simulate P300 model output: randomly detect rectangle 0 or 1
                detected_rect = random.choice([0, 1])
                confidence = random.uniform(0.7, 0.95)
                
                # For demo: always trigger on rectangle 0 to proceed
                if detected_rect == 0:
                    prediction_msg = {
                        'timestamp': time.time(),
                        'prediction': 1,  # 1 = target detected
                        'confidence': confidence,
                        'detected_rect': detected_rect
                    }
                    self.detection_queue.put(prediction_msg)
                    print(f"🧠 P300 detected rectangle {detected_rect} (confidence: {confidence:.3f})")
                    break  # Stop after first rectangle 0 detection
                    
            except Exception as e:
                print(f"Model bridge error: {e}")
                time.sleep(1.0)
    
    def place_rectangles(self):
        self.canvas = tk.Canvas(self, width=self.conf.P300.width, height=self.conf.P300.height, bg=self.conf.P300.canvas_bg)
        self.canvas.grid(row=2, column=0, sticky="nsew")
        rec_1 = self.canvas.create_rectangle(self.conf.P300.rec_gap, self.conf.P300.rec_gap, self.conf.P300.rec_width + self.conf.P300.rec_gap, self.conf.P300.rec_height + self.conf.P300.rec_gap, fill=self.conf.P300.rec_basic_color)
        rec_2 = self.canvas.create_rectangle(self.conf.P300.rec_width * 4 - self.conf.P300.rec_gap, self.conf.P300.rec_height * 4 - self.conf.P300.rec_gap, self.conf.P300.rec_width * 5 - self.conf.P300.rec_gap, self.conf.P300.rec_height * 5 - self.conf.P300.rec_gap, fill=self.conf.P300.rec_basic_color)
        self.rec_ids = [rec_1, rec_2]

class PageSelect(ttk.Frame):
    """
    Page to select from four objects.
    """
    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent  # needed for after / navigation
        print("✅ PageSelect: Successfully transitioned from PageStart!")
        self.p300 = parent.p300
        self.conf = parent.conf
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self.rowconfigure(2, weight=1)

        text = ttk.Label(self, text="Select an Object", anchor="center", font=self.conf.Tk.heading_font)
        text.grid(row=0, column=0, padx=10, pady=10, sticky="ew")
        text = ttk.Label(self, text="Focus on the object you want to pick up", anchor="center")
        text.grid(row=1, column=0, padx=10, pady=10, sticky="ew")
        self.place_rectangles()
        # Prepare two sequential P300 runs: first = object_id, second = destination_id
        self._p300_run_count = 0  # 0 -> selecting object, 1 -> selecting destination
        self.detection_queue = queue.Queue()
        # Ensure parent has storage attributes
        if not hasattr(self.parent, 'object_id'):
            self.parent.object_id = None
        if not hasattr(self.parent, 'destination_id'):
            self.parent.destination_id = None
        # Start internal simulated model bridge (placeholder until real model wired)
        self._bridge_thread = threading.Thread(target=self._p300_model_bridge_multi, daemon=True)
        self._bridge_thread.start()
        self.after(50, self._start_next_p300_run)

    def _start_next_p300_run(self):
        # If we've completed two runs, proceed to PageMove
        if self._p300_run_count >= 2:
            print("🔜 PageSelect: Completed both P300 runs, moving to PageMove")
            self.parent.after(10, lambda: self.parent.update_page(PageMove))
            return

        # Start a model bridge thread for this page if the main app doesn't provide one
        # (PageStart had a simulated bridge; here we reuse the detection_queue)
        # Attach a result callback to capture positive detections
        def result_callback(detected_rect, confidence):
            if self._p300_run_count == 0:
                self.parent.object_id = detected_rect
                print('SELECTEDED ID ISSSSSSSSSS: ', detected_rect, " \n\n\n")
                logging.info(f"PageSelect: Selected object_id={detected_rect} (conf={confidence:.3f})")
            else:
                self.parent.destination_id = detected_rect
                print("DESTINATTION ID ISSSSSSS: ", detected_rect, "\n\n\n")
                logging.info(f"PageSelect: Selected destination_id={detected_rect} (conf={confidence:.3f})")

        # Start blinking in background thread and poll for completion
        # Accept any rectangle as a stop condition for selection
        self.parent.p300.attach_detection_queue(self.detection_queue, accept_any_target=True)
        self.blink_thread = threading.Thread(
            target=self.parent.p300.start,
            args=(self.canvas, self.rec_ids, self.detection_queue),
            kwargs={'latency_offset': 0.0, 'tolerance': 5.0, 'confidence_threshold': 0.70, 'result_callback': result_callback, 'accept_any_target': True},
            daemon=True
        )
        self.blink_thread.start()
        # Poll for blink thread completion; when done, increment counter and start next
        self.after(100, self._check_p300_blink_thread)

    def _check_p300_blink_thread(self):
        try:
            if not self.blink_thread.is_alive():
                # Completed one run
                self._p300_run_count += 1
                print(f"🔁 PageSelect: Completed P300 run {self._p300_run_count}")
                # Small delay before next run to allow UI to settle
                self.after(500, self._start_next_p300_run)
            else:
                self.after(100, self._check_p300_blink_thread)
        except Exception:
            try:
                self.after(200, self._check_p300_blink_thread)
            except Exception:
                pass

    def _p300_model_bridge_multi(self):
        """Simulated model bridge for PageSelect performing two selections.

        This randomly emits detections for any of the 4 rectangles; real implementation
        would forward actual model outputs into detection_queue.
        """
        import random, time as _time
        # Wait a tiny bit for blink thread to start
            time.sleep(1.0)
        while True:
            if self._p300_run_count >= 2:
                # Exit cleanly once both runs are complete
                return
            # Random wait simulating classification latency
            _time.sleep(random.uniform(1.5, 3.5))
            # Double-check mid-loop in case run count changed while sleeping
            if self._p300_run_count >= 2:
                return
            detected_rect = random.randint(0, 3)
            confidence = random.uniform(0.75, 0.95)
            msg = {
                'timestamp': time.time(),
                'prediction': 1,
                'confidence': confidence,
                'detected_rect': detected_rect
            }
            try:
                self.detection_queue.put_nowait(msg)
                print(f"🧠 (Select) P300 detected rect {detected_rect} (run={self._p300_run_count} conf={confidence:.3f})")
            except Exception:
                pass

    def place_rectangles(self):
        self.canvas = tk.Canvas(self, width=self.conf.P300.width, height=self.conf.P300.height, bg=self.conf.P300.canvas_bg)
        self.canvas.grid(row=2, column=0, sticky="nsew")
        rec_1 = self.canvas.create_rectangle(self.conf.P300.rec_gap, self.conf.P300.rec_gap, self.conf.P300.rec_width + self.conf.P300.rec_gap, self.conf.P300.rec_height + self.conf.P300.rec_gap, fill=self.conf.P300.rec_basic_color)
        rec_2 = self.canvas.create_rectangle(self.conf.P300.rec_width * 4 - self.conf.P300.rec_gap, self.conf.P300.rec_gap, self.conf.P300.rec_width * 5 - self.conf.P300.rec_gap, self.conf.P300.rec_height + self.conf.P300.rec_gap, fill=self.conf.P300.rec_basic_color)
        rec_3 = self.canvas.create_rectangle(self.conf.P300.rec_gap, self.conf.P300.rec_height * 4 - self.conf.P300.rec_gap, self.conf.P300.rec_width + self.conf.P300.rec_gap, self.conf.P300.rec_height * 5 - self.conf.P300.rec_gap, fill=self.conf.P300.rec_basic_color)
        rec_4 = self.canvas.create_rectangle(self.conf.P300.rec_width * 4 - self.conf.P300.rec_gap, self.conf.P300.rec_height * 4 - self.conf.P300.rec_gap, self.conf.P300.rec_width * 5 - self.conf.P300.rec_gap, self.conf.P300.rec_height * 5 - self.conf.P300.rec_gap, fill=self.conf.P300.rec_basic_color)
        self.rec_ids = [rec_1, rec_2, rec_3, rec_4]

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
        self.status_lbl = ttk.Label(self, text="Motor Imagery: waiting...", anchor="center", font=self.conf.Tk.heading_font)
        self.status_lbl.grid(row=0, column=0, padx=10, pady=10, sticky="ew")
        self.detail_lbl = ttk.Label(self, text="Imagine closing your right hand to trigger detection", anchor="center")
        self.detail_lbl.grid(row=1, column=0, padx=10, pady=10, sticky="ew")

        # Start MI detection (simulated)
        self._mi_queue = queue.Queue()
        self._mi_detected = False
        self._mi_detection_record = None
        self._mi_sim_thread = None
        self._start_mi_detection()

    def pick_up_or_release(self, is_picked_up):
        title = "Pick up" if not is_picked_up else "Release"
        ttk.Label(self, text=title, anchor="center", font=self.conf.Tk.heading_font).grid(row=0, column=0, padx=10, pady=10, sticky="ew")
        ttk.Label(self, text="Imagine open and close your right hand", anchor="center").grid(row=1, column=0, padx=10, pady=10, sticky="ew")
        self.detect_mi()
        ttk.Label(self, text="Arm is moving", anchor="center").grid(row=0, column=0, padx=10, pady=10, sticky="ew")
        # CommentOutArm
        # arm.pick() if not is_picked_up else arm.drop()
        # CommentOutArm
        # arm.goToDeposit(parent.destination_id) if not is_picked_up
    
    def detect_mi(self):
        # Deprecated path; integrated at __init__ using _start_mi_detection
        return

    # ---------------- MI Integration ----------------
    def _start_mi_detection(self):
        """Initialize MIManager polling on a background thread with simulated inputs."""
        mi_manager: MIManager = self.parent.mi

        def on_detection(detected: bool, confidence: float, ts: float):
            if detected and not self._mi_detected:
                self._mi_detected = True
                self._mi_detection_record = {'confidence': confidence, 'timestamp': ts}
                self.status_lbl.config(text=f"Motor Imagery detected! conf={confidence:.2f}")
                self.detail_lbl.config(text="Executing arm sequence...")
                # Stop manager after small delay (don't immediately cancel threads)
                self.after(300, lambda: mi_manager.stop())
                # Launch arm movement sequence in background so UI stays responsive
                threading.Thread(target=self._execute_arm_sequence, daemon=True).start()

        # Start manager with queue
        mi_manager.start(input_queue=self._mi_queue, result_callback=on_detection, poll_interval=0.1)

        # Simulation thread feeding probabilities
        import threading, random, time as _time
        def _simulate():
            # Wait a moment before feeding
            _time.sleep(0.5)
            while not self._mi_detected and mi_manager._running:
                # Random probability; bias low but occasionally high
                prob = random.uniform(0.2, 0.95)
                try:
                    self._mi_queue.put_nowait({'prob': prob})
                except Exception:
                    pass
                _time.sleep(0.4)
        # Start simulation thread
        self._mi_sim_thread = threading.Thread(target=_simulate, daemon=True)
        self._mi_sim_thread.start()

    # --------------- Arm Movement Sequencing ---------------
    def _execute_arm_sequence(self):
        """Perform the pick and place sequence using previously selected IDs.

        Uses:
          self.parent.object_id (0..3) -> object marker
          self.parent.destination_id (0..3) -> mapped deposit zone
        Assumptions:
          Destination rectangles map to deposit IDs {0:4,1:11,2:4,3:11}.
        """
        try:
            arm = self.parent.arm
            obj_id = getattr(self.parent, 'object_id', None)
            dest_sel = getattr(self.parent, 'destination_id', None)
            # Mapping assumption (adjust if project defines differently)
            dest_map = {0: 4, 1: 11, 2: 4, 3: 11}
            deposit_id = dest_map.get(dest_sel)

            if obj_id is None or dest_sel is None or deposit_id is None:
                # Schedule UI update
                self.after(0, lambda: self.detail_lbl.config(text="Missing selection IDs; skipping arm."))
                # Move to finish after delay
                self.after(1200, lambda: self.parent.update_page(PageFinish))
                return

            # Optionally refresh marker positions (can be slow / blocking)
            try:
                arm._update_markers()
            except Exception:
                pass

            # Move to object marker
            try:
                arm.go_to_position(markerID=obj_id)
            except Exception:
                pass
            # Pick object
            try:
                arm.pick()
            except Exception:
                pass
            # Move to deposit
            try:
                arm.go_to_deposit(deposit_id)
            except Exception:
                pass
            # Drop object
            try:
                arm.drop()
            except Exception:
                pass

            # UI feedback & transition
            self.after(0, lambda: self.detail_lbl.config(text=f"Arm sequence complete (obj {obj_id} -> deposit {deposit_id})."))
            self.after(1500, lambda: self.parent.update_page(PageFinish))
        except Exception as e:
            self.after(0, lambda: self.detail_lbl.config(text=f"Arm sequence error: {e}"))
            self.after(1500, lambda: self.parent.update_page(PageFinish))

class PageFinish(ttk.Frame):
    """
    Final page to ask if the user wants to continue or exit.
    """
    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.conf = parent.conf
        self.columnconfigure(0, weight=1)

        text = ttk.Label(self, text="Actions completed!", anchor="center", font=self.conf.Tk.heading_font)
        text.grid(row=0, column=0, padx=10, pady=10, sticky="ew")
        parent.is_initial = False
        # CommentOutArm
        # parent.arm.resetArm()
        parent.after(10000, lambda: parent.update_page(PageStart)) # Auto return to init page after 10 seconds

if __name__ == "__main__":
    config = Config()
    arm = ArmController()
    p300 = P300Manager(config)
    mi = MIManager()

    app = App(arm=arm, p300=p300, mi=mi, conf=config)
    app.mainloop()
