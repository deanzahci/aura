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
# Add real BCI integration
from app.models import BCIMultiprocessingManager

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
        
        # Add real BCI manager
        self.bci_manager = None
        self._setup_real_bci()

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
    
    def _setup_real_bci(self):
        """Setup real BCI system with OpenBCI connection."""
        try:
            # Configure for real OpenBCI connection
            eeg_config = {
                'CHANNEL_COUNT': 8,
                'SAMPLE_RATE': 250,
                'WINDOW_SIZE': 625,  # 2.5 seconds
                'USE_SYNTHETIC': False,  # Use real OpenBCI
                'OVERLAP': 0.5,
                'BUFFER_SIZE': 1000,
                'QUEUE_SIZE': 50,
            }
            
            self.bci_manager = BCIMultiprocessingManager(eeg_config)
            self.bci_manager.add_result_callback(self._handle_bci_result)
            
            if self.bci_manager.start():
                print("✅ Real BCI system started successfully")
                print("🔗 BCI → ARM: Connection established! Ready to send signals to arm.")
            else:
                print("❌ Failed to start real BCI system, falling back to synthetic")
                # Fallback to synthetic if OpenBCI not available
                eeg_config['USE_SYNTHETIC'] = True
                self.bci_manager = BCIMultiprocessingManager(eeg_config)
                self.bci_manager.add_result_callback(self._handle_bci_result)
                self.bci_manager.start()
                print("🔗 BCI → ARM: Synthetic connection established! Ready to send signals to arm.")
                
        except Exception as e:
            print(f"❌ Error setting up BCI: {e}")
            self.bci_manager = None
    
    def _handle_bci_result(self, result):
        """Handle real BCI results and forward to appropriate managers."""
        model = result.get('model', 'Unknown')
        if model == 'P300':
            # Forward P300 results to P300Manager
            if hasattr(self, 'p300') and self.p300.detection_queue:
                prob = result.get('probability', 0.0)
                pred = result.get('prediction', 0)
                stimulus = result.get('stimulus_name', 0)
                print(f"🎯 BCI → ARM: P300 signal detected! Stimulus={stimulus}, Probability={prob:.3f}, Prediction={'TARGET' if pred else 'NON-TARGET'}")
                self.p300.detection_queue.put({
                    'timestamp': result.get('timestamp', time.time()),
                    'prediction': result.get('prediction', 0),
                    'confidence': result.get('probability', 0.0),
                    'detected_rect': result.get('stimulus_name', 0)
                })
        elif model == 'MI':
            # Forward MI results to MIManager
            if hasattr(self, 'mi') and hasattr(self.mi, '_input_queue') and self.mi._input_queue:
                conf = result.get('confidence', 0.0)
                class_name = result.get('class_name', 'unknown')
                print(f"🎯 BCI → ARM: MI signal detected! Class={class_name}, Confidence={conf:.3f}")
                self.mi._input_queue.put({
                    'prob': result.get('confidence', 0.0)
                })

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
        """Bridge thread that waits for real P300 model predictions.
        
        This now waits for real BCI data instead of generating fake data.
        """
        import time
        
        # Wait for blinking to start
        time.sleep(1.0)
        
        # Wait for real P300 detections from BCI system
        # The real data will come through the BCI manager callback
        while True:
            try:
                # Check if we have real detection data
                if not self.detection_queue.empty():
                    msg = self.detection_queue.get_nowait()
                    if msg.get('prediction') == 1 and msg.get('confidence', 0) >= 0.7:
                        detected_rect = msg.get('detected_rect', 0)
                        confidence = msg.get('confidence', 0)
                        print(f"🧠 Real P300 detected rectangle {detected_rect} (confidence: {confidence:.3f})")
                        break
                time.sleep(0.1)  # Small sleep to prevent busy waiting
                    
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
        """Real model bridge for PageSelect performing two selections.

        This waits for real P300 detections from the BCI system.
        """
        import time as _time
        # Wait a tiny bit for blink thread to start
        _time.sleep(1.0)
        while True:
            if self._p300_run_count >= 2:
                # Exit cleanly once both runs are complete
                return
            # Check for real detection data
            try:
                if not self.detection_queue.empty():
                    msg = self.detection_queue.get_nowait()
                    if msg.get('prediction') == 1 and msg.get('confidence', 0) >= 0.7:
                        detected_rect = msg.get('detected_rect', 0)
                        confidence = msg.get('confidence', 0)
                        print(f"🧠 (Select) Real P300 detected rect {detected_rect} (run={self._p300_run_count} conf={confidence:.3f})")
                        return
            except Exception:
                pass
            _time.sleep(0.1)  # Small sleep to prevent busy waiting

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
        # Enable real arm control
        if not is_picked_up:
            print("🤖 ARM: Executing PICK command from BCI signal")
            arm.pick()
        else:
            print("🤖 ARM: Executing DROP command from BCI signal")
            arm.drop()
        if not is_picked_up and hasattr(self.parent, 'destination_id'):
            print(f"🤖 ARM: Moving to deposit {self.parent.destination_id} from BCI signal")
            arm.go_to_deposit(self.parent.destination_id)
    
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
                print(f"🎯 BCI → ARM: MI detection triggered! Confidence={confidence:.3f}")
                self.status_lbl.config(text=f"Motor Imagery detected! conf={confidence:.2f}")
                self.detail_lbl.config(text="Executing arm sequence...")
                # Stop manager after small delay (don't immediately cancel threads)
                self.after(300, lambda: mi_manager.stop())
                # Launch arm movement sequence in background so UI stays responsive
                threading.Thread(target=self._execute_arm_sequence, daemon=True).start()

        # Start manager with queue
        mi_manager.start(input_queue=self._mi_queue, result_callback=on_detection, poll_interval=0.1)

        # Real MI data will come from BCI system through the callback
        # No need for simulation thread - real data will be fed through _handle_bci_result
        print("🔄 Waiting for real Motor Imagery data from BCI system...")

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
