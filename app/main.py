import tkinter as tk
from tkinter import ttk
import time
import os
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
        
        # Storage for last P300 detection (set by callback)
        self.selected_rect = None
        self.selected_confidence = None
        self._p300_event = threading.Event()
        # Per-run storage: start page, object selection, destination selection
        self.selected_rect_start = None
        self.selected_confidence_start = None
        self.selected_rect_object = None
        self.selected_confidence_object = None
        self.selected_rect_destination = None
        self.selected_confidence_destination = None

        # Add real BCI manager (start in background to avoid blocking UI)
        self.bci_manager = None
        
        # Initialize MI Manager with detection_queue for BCI integration (similar to P300Manager)
        import queue
        self._mi_detection_queue = queue.Queue()
        # Attach detection queue and start queue processing for BCI integration
        self.mi.attach_detection_queue(self._mi_detection_queue)
        self.mi.start()  # Start queue processing immediately
        # print("🔧 [App] MIManager initialized with detection_queue for BCI integration")
        # print(f"🔧 [App] MIManager mode: {self.mi.get_mode()}")
        # print("🔧 [App] MIManager queue processing started")
        
        # Allow overriding P300 detection confidence threshold via env var for testing
                # For 80% accuracy model, optimal threshold is typically 0.65-0.70 (lowered from 0.75)
        # REDUCED to 0.60 based on real ML output analysis showing 0.33-0.64 range
        # P300 confidence threshold (environment variable override supported)
        try:
            self._p300_conf_threshold = float(os.getenv('P300_CONF_THRESHOLD', '0.55'))  # Reduced from 0.65 to 0.55 for better detection with current ML model
        except ValueError:
            self._p300_conf_threshold = 0.55
        
        # Adaptive threshold based on context
        self._adaptive_threshold_enabled = os.getenv('P300_ADAPTIVE_THRESHOLD', 'false').lower() == 'true'
        self._false_positive_count = 0
        self._detection_history = []
        
        # For 80% accuracy models, use context-specific thresholds (lowered from 0.75/0.73)
        self._threshold_by_context = {
            'start': 0.50,      # PageStart - single target, make it easier to detect
            'select': 0.60,     # PageSelect - multiple choices, need sensitivity
            'general': 0.65     # Default fallback
        }
        try:
            threading.Thread(target=self._setup_real_bci, daemon=True).start()
        except Exception:
            # fallback to synchronous start if thread creation fails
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
    
    def destroy(self):
        """Clean shutdown of BCI components before app termination."""
        try:
            # print("🔄 [App] Shutting down BCI components...")
            
            # Stop MIManager
            if hasattr(self, 'mi') and self.mi:
                self.mi.stop(wait=True)
                # print("🔄 [App] MIManager stopped")
            
            # Stop BCIManager
            if hasattr(self, 'bci_manager') and self.bci_manager:
                self.bci_manager.stop()
                # print("🔄 [App] BCIManager stopped")
                
        except Exception as e:
            # print(f"⚠️ [App] Error during cleanup: {e}")
            pass
        finally:
            super().destroy()

    def update_page(self, to_page):
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

        # Reset P300 run count when returning to PageStart to begin new cycle
        if to_page.__name__ == 'PageStart':
            self._p300_run_count = 0
            self.object_id = None
            self.destination_id = None
            # print("🔄 [App] Reset P300 run count and selections for new cycle")

        # Clear all existing widgets to free memory
        for widget in self.winfo_children():
            widget.destroy()

        page = to_page(self) # Create a new page instance
        page.grid(row=0, column=0, sticky="nsew")
        page.tkraise() # Raise the frame to the top
    
    def _setup_real_bci(self):
        """Setup real BCI system with OpenBCI connection."""
        try:
            # print("🔧 [DEBUG] Attempting to setup real BCI system...")
            # Configure for real OpenBCI connection
            eeg_config = {
                # Use 16 channels so that manifest channel indices (e.g. 9,10,11...) are available
                'CHANNEL_COUNT': 16,
                'SAMPLE_RATE': 125,
                'WINDOW_SIZE': 625,  # 2.5 seconds
                'USE_SYNTHETIC': False,  # Use real OpenBCI
                'OVERLAP': 0.5,
                'BUFFER_SIZE': 1000,
                'QUEUE_SIZE': 50,
            }
            
            # print(f"🔧 [DEBUG] Creating BCIMultiprocessingManager with config: {eeg_config}")
            self.bci_manager = BCIMultiprocessingManager(eeg_config)
            self.bci_manager.add_result_callback(self._handle_bci_result)
            
            # print("🔧 [DEBUG] Starting BCI manager...")
            if self.bci_manager.start():
                # print("✅ Real BCI system started successfully")
                # print("🔗 BCI → ARM: Connection established! Ready to send signals to arm.")
                pass
            else:
                # print("❌❌❌ CRITICAL ERROR: Failed to start real BCI system ❌❌❌")
                # print("🚨 [SYSTEM] OpenBCI connection failed - P300 detection will NOT work properly")
                # print("🚨 [SYSTEM] This explains why only rectangle ID 0 is being detected!")
                # print("🚨 [SYSTEM] Please check:")
                # print("🚨 [SYSTEM]   1. OpenBCI device is connected via USB/Bluetooth")
                # print("🚨 [SYSTEM]   2. Device drivers are installed")
                # print("🚨 [SYSTEM]   3. No other applications are using the device")
                # print("🔧 [DEBUG] BCI manager start() returned False")
                # logging.error("Failed to start BCI manager; application will continue without BCI support")
                self.bci_manager = None
                
                # Option to exit the application completely
                import os
                if os.getenv('EXIT_ON_BCI_FAILURE', 'false').lower() == 'true':
                    # print("🚨 [SYSTEM] EXIT_ON_BCI_FAILURE=true - Terminating application")
                    self.destroy()
                    import sys
                    sys.exit(1)
                
        except Exception as e:
            # print(f"❌❌❌ CRITICAL ERROR: Exception setting up BCI: {e} ❌❌❌")
            # print(f"🚨 [SYSTEM] BCI initialization failed with exception: {type(e).__name__}: {e}")
            # print(f"� [SYSTEM] This explains why only rectangle ID 0 is being detected!")
            # print(f"�🔧 [DEBUG] Exception details: {type(e).__name__}: {e}")
            self.bci_manager = None
            
            # Option to exit the application completely
            import os
            if os.getenv('EXIT_ON_BCI_FAILURE', 'false').lower() == 'true':
                # print("🚨 [SYSTEM] EXIT_ON_BCI_FAILURE=true - Terminating application")
                self.destroy()
                import sys
                sys.exit(1)
    
    def _handle_bci_result(self, result):
        """Handle real BCI results and forward to appropriate managers."""
        model = result.get('model', 'Unknown')
        # print(f"🔍 [FLOW] _handle_bci_result called: model={model}")
        # print(f"🔍 [FLOW] Full BCI result: {result}")
        
        # Skip status messages - these are not detection results
        if result.get('type') == 'status':
            # print(f"🔍 [FLOW] Skipping status message: {result.get('message', 'Unknown status')}")
            if 'P300 model ready' in result.get('message', ''):
                # print(f"2025-09-02 16:19:11,922 - INFO - Detected P300 model ready signal")
                # print(f"2025-09-02 16:19:11,922 - INFO - Starting EEG acquisition after P300 ready")
                pass
            return
        
        if model == 'P300':
            # Forward P300 results to P300Manager
            # print(f"🔍 [FLOW] Checking P300Manager: hasattr(p300)={hasattr(self, 'p300')}, detection_queue={getattr(self.p300, 'detection_queue', None) is not None if hasattr(self, 'p300') else 'N/A'}")
            
            if hasattr(self, 'p300') and self.p300.detection_queue:
                # Normalize potential legacy / inverted schemas
                raw_pred = result.get('prediction')
                raw_prob = result.get('probability')
                raw_conf = result.get('confidence')
                # print(f"🔍 [FLOW] Raw BCI values: prediction={raw_pred}, probability={raw_prob}, confidence={raw_conf}")
                
                # Detect old wrapper ordering (prediction=probability float, confidence=class flag)
                if (raw_prob is None and isinstance(raw_pred, float) and (raw_conf in (0.0, 1.0)) and raw_pred in (0.0, 0.5)):
                    # logging.debug("Detected legacy P300 schema inversion; remapping fields")
                    pass
                # Prefer explicit probability
                prob = None
                if isinstance(raw_prob, (int, float)):
                    prob = float(raw_prob)
                elif isinstance(raw_pred, float) and 0.0 <= raw_pred <= 1.0:
                    prob = float(raw_pred)
                elif isinstance(raw_conf, (int, float)):
                    prob = float(raw_conf)
                else:
                    prob = 0.0
                # Derive prediction (binary)
                if isinstance(raw_pred, (int, float)) and raw_pred in (0, 1):
                    pred = int(raw_pred)
                elif isinstance(raw_pred, float) and 0.0 <= raw_pred <= 1.0:
                    pred = 1 if raw_pred >= 0.5 else 0
                elif isinstance(raw_conf, (int, float)) and raw_conf in (0, 1):
                    pred = int(raw_conf)
                else:
                    pred = 1 if prob >= 0.5 else 0
                # Accept multiple possible stimulus keys from different producers
                # CRITICAL FIX: Get stimulus from result, validate it's not None/missing
                stimulus = result.get('stimulus_name')
                if stimulus is None:
                    stimulus = result.get('stimulus')
                if stimulus is None:
                    stimulus = result.get('detected_rect')
                
                # Enhanced validation and debugging
                # print(f"🔍 [FLOW] BCI result keys: {list(result.keys())}")
                # print(f"🔍 [FLOW] Raw stimulus values: stimulus_name={result.get('stimulus_name')}, stimulus={result.get('stimulus')}, detected_rect={result.get('detected_rect')}")
                # print(f"🔍 [FLOW] Final stimulus extracted: {stimulus}")
                
                # CRITICAL FIX: If stimulus is not available, log error and skip processing
                if stimulus is None:
                    # print(f"🚨 [FLOW] ❌ P300 result DROPPED: Stimulus ID not found in BCI result")
                    # print(f"🚨 [FLOW] ❌ Available keys: {list(result.keys())}")
                    # print(f"🚨 [FLOW] ❌ Full result: {result}")
                    # logging.error(f"P300 result dropped: No stimulus ID found. Keys: {list(result.keys())}")
                    return
                
                print(f"🎯 BCI → ARM: P300 signal detected! Stimulus={stimulus}, Probability={prob:.3f}, Prediction={'TARGET' if pred else 'NON-TARGET'}")
                # print(f"🔍 [FLOW] Processed values: stimulus={stimulus}, prob={prob}, pred={pred}")
                
                # Publish a message that contains both common key names so downstream
                # consumers (P300Manager, bridges) can read whichever they expect.
                msg = {
                    'timestamp': result.get('timestamp', time.time()),
                    'prediction': pred,
                    'confidence': prob,  # alias
                    'probability': prob,
                    'detected_rect': stimulus,
                    'stimulus_name': stimulus,
                }
                try:
                    # print(f"🔍 [FLOW] Putting message to P300Manager.detection_queue: {msg}")
                    self.p300.detection_queue.put(msg)
                    # print(f"🔍 [FLOW] ✅ Message successfully queued to P300Manager")
                except Exception as e:
                    # If putting to queue fails, log and continue
                    # print(f"🔍 [FLOW] ❌ Failed to put P300 message into detection_queue: {e}")
                    # logging.debug("Failed to put P300 message into detection_queue")
                    pass
            else:
                # print(f"�🚨🚨 CRITICAL: P300Manager not ready - ML signal DROPPED! 🚨🚨🚨")
                # print(f"🚨 [SYSTEM] P300Manager detection_queue is not available")
                # print(f"🚨 [SYSTEM] This means real BCI signals are being lost!")
                pass
        elif model == 'MI':
            # Forward MI results to MIManager via the new detection_queue system (similar to P300)
            if hasattr(self, 'mi') and hasattr(self.mi, 'detection_queue') and self.mi.detection_queue:
                conf = result.get('confidence', 0.0)
                class_name = result.get('class_name', 'unknown')
                prediction = result.get('prediction', 0)
                
                # print(f"🎯 BCI → ARM: MI signal detected! Class={class_name}, Confidence={conf:.3f}, Prediction={prediction}")
                # print(f"🔍 [FLOW] Forwarding MI result to MIManager.detection_queue")
                
                # Record the detection
                self._on_mi_detected(prediction == 1, conf, class_name)
                
                # Send to MIManager's detection_queue (same pattern as P300)
                msg = {
                    'timestamp': result.get('timestamp', time.time()),
                    'prediction': prediction,
                    'confidence': conf,
                    'class_name': class_name,
                    'type': 'prediction'  # Add type for consistency
                }
                
                try:
                    # print(f"🔍 [FLOW] Putting message to MIManager.detection_queue: {msg}")
                    self.mi.detection_queue.put(msg)
                    # print(f"🔍 [FLOW] ✅ MI result successfully queued to MIManager")
                except Exception as e:
                    # print(f"🔍 [FLOW] ❌ Failed to put MI message into detection_queue: {e}")
                    # logging.debug("Failed to put MI message into detection_queue")
                    pass
            else:
                # print(f"🚨🚨 CRITICAL: MIManager detection_queue not ready - MI signal DROPPED! 🚨🚨🚨")
                # print(f"🚨 [SYSTEM] MIManager.detection_queue is not available")
                # print(f"🚨 [SYSTEM] This means real MI BCI signals are being lost!")
                # print(f"🚨 [SYSTEM] MIManager mode: {getattr(self.mi, 'detection_mode', 'unknown') if hasattr(self, 'mi') else 'no MI manager'}")
                pass

    def _on_p300_detected(self, detected_rect: int, confidence: float, slot: str = None):
        """Called by P300Manager when a positive detection occurs.

        Stores the detected rectangle and confidence on the App instance and
        signals any waiters.
        """
        try:
            idx = int(detected_rect)
            conf = float(confidence)
            # Store according to slot if provided, otherwise update generic fields
            if slot == 'start':
                self.selected_rect_start = idx
                self.selected_confidence_start = conf
            elif slot == 'object':
                self.selected_rect_object = idx
                self.selected_confidence_object = conf
            elif slot == 'destination':
                self.selected_rect_destination = idx
                self.selected_confidence_destination = conf
            else:
                self.selected_rect = idx
                self.selected_confidence = conf
            # Signal any synchronous waiter
            try:
                self._p300_event.set()
            except Exception:
                pass
            # Schedule a lightweight UI-safe update (print for now)
            try:
                # Show the most recent detection summary
                # self.after(0, lambda: print(f"App: P300 detected rect={idx} slot={slot} conf={conf:.3f}"))
                pass
            except Exception:
                pass
        except Exception as e:
            # logging.debug(f"_on_p300_detected error: {e}")
            pass

    def _on_mi_detected(self, detected: bool, confidence: float, class_name: str = None):
        """Called when MI detection occurs. Store detection info for debugging."""
        try:
            # print(f"🎯 [App] MI detection: detected={detected}, confidence={confidence:.3f}, class={class_name}")
            # Store latest MI detection for debugging/monitoring
            self._latest_mi_detection = {
                'timestamp': time.time(),
                'detected': detected,
                'confidence': confidence,
                'class_name': class_name or 'unknown'
            }
        except Exception as e:
            # logging.debug(f"_on_mi_detected error: {e}")
            pass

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
        
        # No longer need model bridge - BCI manager will feed detection_queue directly
        # through _handle_bci_result callback

        # Start P300Manager blinking in a background thread with detection queue
        # Normalize detection messages to the local rec index before forwarding
        def _page_callback(detected_rect, confidence):
            try:
                # If detected_rect is a canvas id, map to index
                if detected_rect in self.rec_ids:
                    idx = self.rec_ids.index(detected_rect)
                else:
                    # If it's numeric index, coerce and clamp via modulo to page rect count
                    try:
                        idx = int(detected_rect) % len(self.rec_ids)
                    except Exception:
                        idx = 0
                # Store as 'start' slot
                self.parent._on_p300_detected(idx, confidence, slot='start')
            except Exception:
                try:
                    self.parent._on_p300_detected(detected_rect, confidence, slot='start')
                except Exception:
                    pass

        def _stimulus_callback(stimulus_rect):
            # Notify BCI manager about current stimulus
            # print(f"🔍 [FLOW] _stimulus_callback called: stimulus_rect={stimulus_rect}")
            if self.parent.bci_manager:
                self.parent.bci_manager.set_current_stimulus(stimulus_rect)

        # print(f"🔍 [FLOW] PageStart: Setting up P300Manager with detection_queue={self.detection_queue}")
        # print(f"🔍 [FLOW] PageStart: P300Manager current detection_queue={getattr(self.p300, 'detection_queue', 'None')}")
        
        self.blink_thread = threading.Thread(
            target=self.p300.start,
            args=(self.canvas, self.rec_ids, self.detection_queue),
            kwargs={'latency_offset': 0.0, 'tolerance': 5.0, 'confidence_threshold': 0.50, 'result_callback': _page_callback, 'stimulus_callback': _stimulus_callback, 'accept_any_target': False},
            daemon=True
        )
        # Ensure P300Manager uses the app-level threshold and target index explicitly.
        try:
            # force manager-level threshold so direct puts (from App._handle_bci_result)
            # are evaluated against the same threshold we passed to start().
            self.p300.confidence_threshold = 0.50  # Lower threshold for PageStart
            # default start target is the first rectangle (index 0)
            self.p300.target_rec_id = 0
            # print(f"🔍 [FLOW] PageStart: P300Manager configured - threshold={self.p300.confidence_threshold}, target_rec_id={self.p300.target_rec_id}")
        except Exception:
            pass
        self.blink_thread.start()
        # print(f"🔍 [FLOW] PageStart: Blink thread started")
        
        # Verify P300Manager detection_queue is now set
        # print(f"🔍 [FLOW] PageStart: After start() - P300Manager detection_queue={getattr(self.p300, 'detection_queue', 'None') is not None}")

        # Start polling to detect when the blink thread finishes and then move to next page
        # Use this Frame's after so callbacks run on the Tk mainloop
        self.after(1000, self.check_blink_thread)

    def check_blink_thread(self):
        """Poll the blink thread; when it finishes, request the App to change page.

        This method re-schedules itself until the background thread is no longer alive.
        """
        try:
            if not self.blink_thread.is_alive():
                # Instrumentation: report why it stopped
                try:
                    stop_reason = getattr(self.p300, 'stop_reason', None)
                    cycle_count = getattr(self.p300, '_stim_cycle_count', None)
                    det_log = list(getattr(self.p300, '_detection_trigger_log', []) )[-3:]
                    # print(f"🔄 PageStart: Blink thread finished (stop_reason={stop_reason}, cycles={cycle_count}) -> Transitioning to PageSelect...")
                    # print(f"🔄 PageStart: Last detection evaluations (tail): {det_log}")
                except Exception:
                    # print("🔄 PageStart: Blink thread finished (instrumentation error) -> Transitioning to PageSelect...")
                    pass
                # Schedule the page update on the App instance (parent) shortly after
                print("P300 detected; proceed to start application")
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
        # print("✅ PageSelect: Successfully transitioned from PageStart!")
        self.p300 = parent.p300
        self.conf = parent.conf
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self.rowconfigure(2, weight=1)

        # Create dynamic labels that will be updated based on current run
        self.heading_label = ttk.Label(self, text="Select an Object", anchor="center", font=self.conf.Tk.heading_font)
        self.heading_label.grid(row=0, column=0, padx=10, pady=10, sticky="ew")
        self.instruction_label = ttk.Label(self, text="Focus on the object you want to pick up", anchor="center")
        self.instruction_label.grid(row=1, column=0, padx=10, pady=10, sticky="ew")
        self.place_rectangles()
        # Prepare two sequential P300 runs: first = object_id, second = destination_id
        # Move run count to parent to persist across page transitions
        if not hasattr(self.parent, '_p300_run_count'):
            self.parent._p300_run_count = 0  # 0 -> selecting object, 1 -> selecting destination
        self.detection_queue = queue.Queue()
        
        # Timing configuration
        self._run_interval_seconds = 5.0  # Adjustable delay between runs
        self._initial_delay_seconds = 5.0  # Delay before first run starts
        
        # Ensure parent has storage attributes
        if not hasattr(self.parent, 'object_id'):
            self.parent.object_id = None
        if not hasattr(self.parent, 'destination_id'):
            self.parent.destination_id = None
        # No longer need model bridge - BCI manager will feed detection_queue directly
        # through _handle_bci_result callback
        
        # Add initial delay before starting first P300 run
        # print(f"🔄 PageSelect: Waiting {self._initial_delay_seconds} seconds before starting first run")
        self.after(int(self._initial_delay_seconds * 1000), self._start_next_p300_run)

    def _update_ui_text_for_run(self):
        """Update the UI text based on the current run count"""
        if self.parent._p300_run_count == 0:
            # Object selection run
            heading_text = "Select an Object"
            instruction_text = "Focus on the object you want to pick up"
        elif self.parent._p300_run_count == 1:
            # Destination selection run
            heading_text = "Select Destination"
            instruction_text = "Focus on where you want to place the object"
        else:
            # Should not happen, but fallback
            heading_text = "Selection Complete"
            instruction_text = "All selections completed"
        
        # Update labels safely on main thread
        try:
            self.heading_label.config(text=heading_text)
            self.instruction_label.config(text=instruction_text)
            # print(f"🎨 [PageSelect] Updated UI text: '{heading_text}' | '{instruction_text}'")
        except Exception as e:
            # print(f"⚠️ [PageSelect] Failed to update UI text: {e}")
            pass

    def _start_next_p300_run(self):
        start_time = time.time()
        # print(f"🚀 [PageSelect] _start_next_p300_run called at {start_time:.3f}, current run count: {self.parent._p300_run_count}")
        
        # DEBUG: Check BCI manager status
        if hasattr(self.parent, 'bci_manager') and self.parent.bci_manager:
            # print(f"🔍 [DEBUG] BCI Manager is ACTIVE and running")
            pass
        else:
            # print(f"�🚨🚨 CRITICAL: BCI Manager is NOT ACTIVE! 🚨🚨🚨")
            # print(f"🚨 [SYSTEM] This is WHY only rectangle ID 0 is being detected!")
            # print(f"🚨 [SYSTEM] Without real BCI signals, P300 detection falls back to default behavior")
            # print(f"🚨 [SYSTEM] Real ML predictions are NOT being received!")
            pass
        
        # Update UI text for the current run
        self._update_ui_text_for_run()
        
        # If we've completed two runs, proceed to PageMove
        if self.parent._p300_run_count >= 2:
            # print("🔜 PageSelect: Completed both P300 runs, moving to PageMove")
            # DISABLED: Auto-advance based on run count - wait for actual P300 detection
            # self.parent.after(10, lambda: self.parent.update_page(PageMove))
            # print("🔄 PageSelect: Auto-advance disabled - waiting for P300 detection to proceed")
            return

        # print(f"🎯 [PageSelect] Starting P300 run {self.parent._p300_run_count + 1} ({'object' if self.parent._p300_run_count == 0 else 'destination'} selection)")
        # print(f"🎯 [PageSelect] Canvas rectangles: {self.rec_ids}")
        # print(f"🎯 [PageSelect] P300 threshold: {getattr(self.parent, '_p300_conf_threshold', 'unknown')}")

        # Store run start time for interval tracking
        if not hasattr(self, '_run_start_times'):
            self._run_start_times = []
        self._run_start_times.append(start_time)
        
        if len(self._run_start_times) > 1:
            interval = start_time - self._run_start_times[-2]
            # print(f"⏱️ [PageSelect] Time since last run start: {interval:.2f} seconds")

        # Start a model bridge thread for this page if the main app doesn't provide one
        # (PageStart had a simulated bridge; here we reuse the detection_queue)
        # Attach a result callback to capture positive detections
        def result_callback(detected_rect, confidence):
            detection_time = time.time()
            # print(f"🎯 [PageSelect] result_callback called at {detection_time:.3f}: detected_rect={detected_rect}, confidence={confidence:.3f}")
            # print(f"🎯 [PageSelect] Current run count: {self.parent._p300_run_count}")
            # print(f"⏱️ [PageSelect] Time from run start to detection: {detection_time - start_time:.2f} seconds")
            
            if self.parent._p300_run_count == 0:
                self.parent.object_id = detected_rect
                # print(f'🎯 [PageSelect] OBJECT SELECTED: ID={detected_rect}, confidence={confidence:.3f}')
                # print('SELECTEDED ID ISSSSSSSSSS: ', detected_rect, " \n\n\n")
                # logging.info(f"PageSelect: Selected object_id={detected_rect} (conf={confidence:.3f})")
                # Increment counter after object selection
                self.parent._p300_run_count += 1
                # print(f"🔄 [PageSelect] Updated run count to {self.parent._p300_run_count} after object selection")
            else:
                self.parent.destination_id = detected_rect
                # print(f'🎯 [PageSelect] DESTINATION SELECTED: ID={detected_rect}, confidence={confidence:.3f}')
                # print("DESTINATTION ID ISSSSSSS: ", detected_rect, "\n\n\n")
                # logging.info(f"PageSelect: Selected destination_id={detected_rect} (conf={confidence:.3f})")
                # Increment counter after destination selection
                self.parent._p300_run_count += 1
                # print(f"🔄 [PageSelect] Updated run count to {self.parent._p300_run_count} after destination selection")
                # Both object and destination selected - proceed to PageMove
                # print("🔜 PageSelect: P300 detected both selections, moving to PageMove")
                self.parent.after(500, lambda: self.parent.update_page(PageMove))

        # Wrap the page callback and the App-level callback so both receive detections
        def combined_callback(detected_rect, confidence):
            # print(f"🔍 [PageSelect] combined_callback called: detected_rect={detected_rect}, confidence={confidence:.3f}")
            # print(f"🔍 [PageSelect] self.rec_ids={self.rec_ids}")
            # print(f"🔍 [PageSelect] _p300_run_count={self.parent._p300_run_count}")
            
            # Rectangle position mapping for user reference:
            position_map = {
                self.rec_ids[0]: "top-left (index 0)",
                self.rec_ids[1]: "top-right (index 1)", 
                self.rec_ids[2]: "bottom-left (index 2)",
                self.rec_ids[3]: "bottom-right (index 3)"
            }
            
            if detected_rect in position_map:
                # print(f"🔍 [PageSelect] detected_rect {detected_rect} is at {position_map[detected_rect]}")
                pass
            
            # Normalize detected_rect to this page's rectangle index
            try:
                if detected_rect in self.rec_ids:
                    norm = self.rec_ids.index(detected_rect)
                    position = ["top-left", "top-right", "bottom-left", "bottom-right"][norm]
                    # print(f"🔍 [PageSelect] detected_rect {detected_rect} found in rec_ids at index {norm} ({position})")
                else:
                    try:
                        norm = int(detected_rect) % len(self.rec_ids)
                        position = ["top-left", "top-right", "bottom-left", "bottom-right"][norm]
                        # print(f"🔍 [PageSelect] detected_rect {detected_rect} not in rec_ids, normalized to {norm} ({position})")
                    except Exception as e:
                        norm = 0
                        # print(f"🔍 [PageSelect] Error normalizing detected_rect {detected_rect}: {e}, defaulting to 0 (top-left)")
            except Exception as e:
                norm = 0
                # print(f"🔍 [PageSelect] Exception in normalization: {e}, defaulting to 0 (top-left)")

            # print(f"🔍 [PageSelect] Final normalized rect: {norm} = {['top-left', 'top-right', 'bottom-left', 'bottom-right'][norm]}")

            try:
                result_callback(norm, confidence)
            except Exception as e:
                # print(f"🔍 [PageSelect] Error in result_callback: {e}")
                pass
            try:
                # Forward to App-level storage callback
                slot = 'object' if self.parent._p300_run_count == 0 else 'destination'
                self.parent._on_p300_detected(norm, confidence, slot=slot)
            except Exception as e:
                pass
                # print(f"🔍 [PageSelect] Error in _on_p300_detected: {e}")
        
        def _stimulus_callback(stimulus_rect):
            # print(f"💡 [PageSelect] Stimulus callback: rect={stimulus_rect}")
            # Notify BCI manager about current stimulus
            if self.parent.bci_manager:
                # print(f"💡 [PageSelect] Setting stimulus {stimulus_rect} in BCI manager")
                self.parent.bci_manager.set_current_stimulus(stimulus_rect)
            else:
                pass
                # print(f"💡 [PageSelect] No BCI manager available")

        # Start blinking in background thread and poll for completion
        # Accept any rectangle as a stop condition for selection
        # Ensure the P300Manager uses the same threshold and accepts any target
        try:
            self.parent.p300.confidence_threshold = float(getattr(self.parent, '_p300_conf_threshold', 0.0))
            self.parent.p300.target_rec_id = 0
            # print(f"🔧 [PageSelect] P300 Manager configured: threshold={self.parent.p300.confidence_threshold}, target_rec_id={self.parent.p300.target_rec_id}")
        except Exception as e:
            pass
            # print(f"🔧 [PageSelect] Error configuring P300 Manager: {e}")
            
        # CRITICAL: Reset P300Manager state before each run to prevent stimulus carryover
        # print(f"🔄 [PageSelect] Resetting P300Manager state before run...")
        try:
            # Stop any existing P300 process
            if hasattr(self.parent.p300, 'stop'):
                self.parent.p300.stop()
                # print(f"🔄 [PageSelect] Stopped existing P300 process")
            
            # Wait a moment for full stop
            time.sleep(0.1)
            
            # Reset P300Manager internal state
            if hasattr(self.parent.p300, 'reset_state'):
                self.parent.p300.reset_state()
                # print(f"🔄 [PageSelect] Called reset_state on P300Manager")
                
            # Clear any stale stimulus settings
            if self.parent.bci_manager:
                self.parent.bci_manager.set_current_stimulus(None)
                # print(f"🔄 [PageSelect] Cleared stimulus in BCI manager")
                
            # Force garbage collection to clean up any stale state
            import gc
            gc.collect()
            # print(f"🔄 [PageSelect] Forced garbage collection")
            
            # Small delay to ensure clean state
            time.sleep(0.2)
            
        except Exception as e:
            pass
            # print(f"🔄 [PageSelect] Warning: Error during P300 reset: {e}")

        # print(f"🔧 [PageSelect] Attaching detection queue with accept_any_target=True")
        self.parent.p300.attach_detection_queue(self.detection_queue, accept_any_target=True, result_callback=combined_callback, stimulus_callback=_stimulus_callback)
        
        # print(f"🔧 [PageSelect] Starting blink thread with parameters:")
        # print(f"🔧 [PageSelect]   - canvas: {self.canvas}")
        # print(f"🔧 [PageSelect]   - rec_ids: {self.rec_ids}")
        # print(f"🔧 [PageSelect]   - confidence_threshold: {self.parent._p300_conf_threshold}")
        # print(f"🔧 [PageSelect]   - accept_any_target: True")
        
        self.blink_thread = threading.Thread(
            target=self.parent.p300.start,
            args=(self.canvas, self.rec_ids, self.detection_queue),
            kwargs={'latency_offset': 0.0, 'tolerance': 5.0, 'confidence_threshold': self.parent._p300_conf_threshold, 'result_callback': combined_callback, 'accept_any_target': True, 'stimulus_callback': _stimulus_callback},
            daemon=True
        )
        self.blink_thread.start()
        # print(f"🔧 [PageSelect] Blink thread started, polling for completion...")
        # Poll for blink thread completion; when done, increment counter and start next
        self.after(100, self._check_p300_blink_thread)

    def _check_p300_blink_thread(self):
        try:
            if not self.blink_thread.is_alive():
                # Completed one run - but don't increment counter here since it's handled in result_callback
                completion_time = time.time()
                current_run = self.parent._p300_run_count  # Already updated in result_callback
                # print(f"🔁 PageSelect: Completed P300 run {current_run} at {completion_time:.3f}")
                # print(f"🔁 PageSelect: Current object_id={getattr(self.parent, 'object_id', 'None')}")
                # print(f"🔁 PageSelect: Current destination_id={getattr(self.parent, 'destination_id', 'None')}")
                # Add configurable delay before next run to allow user to prepare for different selection
                wait_duration = self._run_interval_seconds  # Use configurable interval
                # print(f"🔁 PageSelect: Waiting {wait_duration} seconds before next run...")
                # print(f"🔁 PageSelect: Next run will start at approximately {completion_time + wait_duration:.3f}")
                self.after(int(wait_duration * 1000), self._start_next_p300_run)
            else:
                self.after(100, self._check_p300_blink_thread)
        except Exception as e:
            # print(f"🔁 PageSelect: Error in _check_p300_blink_thread: {e}")
            try:
                self.after(200, self._check_p300_blink_thread)
            except Exception as e2:
                pass
                # print(f"🔁 PageSelect: Error in recovery: {e2}")

    def place_rectangles(self):
        self.canvas = tk.Canvas(self, width=self.conf.P300.width, height=self.conf.P300.height, bg=self.conf.P300.canvas_bg)
        self.canvas.grid(row=2, column=0, sticky="nsew")
        
        # Calculate proper positioning for 4 corners
        canvas_width = self.conf.P300.width
        canvas_height = self.conf.P300.height
        rec_width = self.conf.P300.rec_width
        rec_height = self.conf.P300.rec_height
        gap = self.conf.P300.rec_gap
        
        # Top-left
        rec_1 = self.canvas.create_rectangle(gap, gap, rec_width + gap, rec_height + gap, fill=self.conf.P300.rec_basic_color)
        # Top-right
        rec_2 = self.canvas.create_rectangle(canvas_width - rec_width - gap, gap, canvas_width - gap, rec_height + gap, fill=self.conf.P300.rec_basic_color)
        # Bottom-left  
        rec_3 = self.canvas.create_rectangle(gap, canvas_height - rec_height - gap, rec_width + gap, canvas_height - gap, fill=self.conf.P300.rec_basic_color)
        # Bottom-right
        rec_4 = self.canvas.create_rectangle(canvas_width - rec_width - gap, canvas_height - rec_height - gap, canvas_width - gap, canvas_height - gap, fill=self.conf.P300.rec_basic_color)
        self.rec_ids = [rec_1, rec_2, rec_3, rec_4]
        # print(f"🎨 [PageSelect] Rectangle layout created:")
        # print(f"🎨 [PageSelect] rec_1 (top-left): ID={rec_1}")
        # print(f"🎨 [PageSelect] rec_2 (top-right): ID={rec_2}")
        # print(f"🎨 [PageSelect] rec_3 (bottom-left): ID={rec_3}")
        # print(f"🎨 [PageSelect] rec_4 (bottom-right): ID={rec_4}")
        # print(f"🎨 [PageSelect] rec_ids list: {self.rec_ids}")
        # print(f"🎨 [PageSelect] Canvas size: {self.conf.P300.width}x{self.conf.P300.height}")
        # print(f"🎨 [PageSelect] Rectangle mapping:")
        # print(f"🎨 [PageSelect]   Index 0 -> Rectangle ID {rec_1} (top-left)")
        # print(f"🎨 [PageSelect]   Index 1 -> Rectangle ID {rec_2} (top-right)") 
        # print(f"🎨 [PageSelect]   Index 2 -> Rectangle ID {rec_3} (bottom-left)")
        # print(f"🎨 [PageSelect]   Index 3 -> Rectangle ID {rec_4} (bottom-right)")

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

        # Initialize MI detection state (use App-level MIManager)
        self._mi_detected = False
        self._mi_detection_record = None
        
        # Step 4.1: Add staged arm control state
        self._arm_stage = 'pick'  # 'pick', 'drop', 'complete'
        self._stage_completed = False
        
        # Set up MI detection callback to use the App-level MIManager
        self._setup_mi_detection_callback()
        # print("🔄 [PageMove] Using App-level MIManager for MI detection integration")
        # print(f"🎯 [PageMove] Arm control stage: {self._arm_stage}")
        
        # Update initial UI for pick stage
        self._update_ui_for_stage()

    def pick_up_or_release(self, is_picked_up):
        title = "Pick up" if not is_picked_up else "Release"
        ttk.Label(self, text=title, anchor="center", font=self.conf.Tk.heading_font).grid(row=0, column=0, padx=10, pady=10, sticky="ew")
        ttk.Label(self, text="Imagine open and close your right hand", anchor="center").grid(row=1, column=0, padx=10, pady=10, sticky="ew")
        self.detect_mi()
        ttk.Label(self, text="Arm is moving", anchor="center").grid(row=0, column=0, padx=10, pady=10, sticky="ew")
        # Enable real arm control
        if not is_picked_up:
            print("ARM: Executing PICK command from BCI signal")
            self.parent.arm.pick()
        else:
            print("ARM: Executing DROP command from BCI signal")
            self.parent.arm.drop()
        if not is_picked_up and hasattr(self.parent, 'destination_id'):
            # print(f"🤖 ARM: Moving to deposit {self.parent.destination_id} from BCI signal")
            self.parent.arm.go_to_deposit(self.parent.destination_id)
    
    def detect_mi(self):
        # Deprecated path; now handled by detection_queue integration
        return

    # ---------------- Step 4: Staged Arm Control ----------------
    def _update_ui_for_stage(self):
        """Update UI text based on current arm control stage."""
        if self._arm_stage == 'pick':
            self.status_lbl.config(text="Stage 1: Pick Object")
            self.detail_lbl.config(text="Imagine closing your right hand to PICK the object")
        elif self._arm_stage == 'drop':
            self.status_lbl.config(text="Stage 2: Drop Object")
            self.detail_lbl.config(text="Imagine closing your right hand to DROP the object")
        elif self._arm_stage == 'complete':
            self.status_lbl.config(text="Arm Sequence Complete!")
            self.detail_lbl.config(text="Moving to finish page...")

    # ---------------- MI Integration ----------------
    def _setup_mi_detection_callback(self):
        """Setup MI detection using the App-level MIManager detection_queue mode."""
        
        # Verify MIManager is in detection_queue mode
        if self.parent.mi.get_mode() != 'queue':
            # print("🚨 [PageMove] ERROR: MIManager not in queue mode!")
            # print(f"🚨 [PageMove] Current mode: {self.parent.mi.get_mode()}")
            # print("🚨 [PageMove] PageMove requires MIManager in queue mode for BCI integration")
            return
        
        def on_detection(detected: bool, confidence: float, ts: float):
            if detected and not self._stage_completed:
                self._stage_completed = True  # Prevent multiple triggers
                # print(f"🎯 BCI → ARM: MI detection triggered! Stage={self._arm_stage}, Confidence={confidence:.3f}")
                
                if self._arm_stage == 'pick':
                    # Stage 1: Pick sequence
                    self.status_lbl.config(text=f"Executing PICK (conf={confidence:.2f})")
                    self.detail_lbl.config(text="Moving arm to pick object...")
                    
                    # Execute pick sequence in background
                    threading.Thread(target=self._execute_pick_sequence, daemon=True).start()
                    
                elif self._arm_stage == 'drop':
                    # Stage 2: Drop sequence
                    self.status_lbl.config(text=f"Executing DROP (conf={confidence:.2f})")
                    self.detail_lbl.config(text="Moving arm to drop object...")
                    
                    # Execute drop sequence in background
                    threading.Thread(target=self._execute_drop_sequence, daemon=True).start()
                    
                else:
                    pass
                    # print(f"🚨 [PageMove] Unexpected arm stage: {self._arm_stage}")

        # Set detection callback for queue mode (no need to restart MIManager)
        self.parent.mi.set_detection_callback(on_detection)
        
        # print("🔄 [PageMove] Using App-level MIManager detection_queue mode")
        # print("🔄 [PageMove] MI detection callback configured for BCI integration")
        # print("🔄 [PageMove] Waiting for real Motor Imagery data from BCI system...")

    # --------------- Arm Movement Sequencing ---------------
    def _execute_pick_sequence(self):
        """Stage 1: Execute pick sequence (move to object + pick)."""
        try:
            arm = self.parent.arm
            obj_id = getattr(self.parent, 'object_id', None)
            
            if obj_id is None:
                self.after(0, lambda: self.detail_lbl.config(text="Missing object ID; skipping pick."))
                self.after(1500, self._advance_to_drop_stage)
                return

            # print(f"🤖 ARM: Stage 1 - PICK sequence started (object {obj_id})")
            
            # Optionally refresh marker positions
            try:
                arm._update_markers()
            except Exception:
                pass

            # Move to object marker
            try:
                # print(f"🤖 ARM: Moving to object {obj_id}")
                arm.go_to_position(markerID=obj_id)
            except Exception as e:
                pass
                # print(f"🤖 ARM: Failed to move to object {obj_id}: {e}")

            # Pick object
            try:
                # print(f"🤖 ARM: Picking object {obj_id}")
                arm.pick()
            except Exception as e:
                pass
                # print(f"🤖 ARM: Failed to pick object {obj_id}: {e}")

            # UI feedback and advance to drop stage
            self.after(0, lambda: self.detail_lbl.config(text=f"Object {obj_id} picked! Ready for drop stage."))
            # print(f"🤖 ARM: Stage 1 complete - object {obj_id} picked")
            
            # Advance to drop stage after delay
            self.after(1500, self._advance_to_drop_stage)
            
        except Exception as e:
            self.after(0, lambda: self.detail_lbl.config(text=f"Pick sequence error: {e}"))
            self.after(1500, self._advance_to_drop_stage)

    def _execute_drop_sequence(self):
        """Stage 2: Execute drop sequence (move to deposit + drop)."""
        try:
            arm = self.parent.arm
            dest_sel = getattr(self.parent, 'destination_id', None)
            # Mapping assumption (adjust if project defines differently)
            dest_map = {0: 4, 1: 11, 2: 4, 3: 11}
            deposit_id = dest_map.get(dest_sel)

            if dest_sel is None or deposit_id is None:
                self.after(0, lambda: self.detail_lbl.config(text="Missing destination ID; skipping drop."))
                self.after(1500, self._complete_arm_sequence)
                return

            # print(f"🤖 ARM: Stage 2 - DROP sequence started (destination {dest_sel} -> deposit {deposit_id})")

            # Move to deposit
            try:
                # print(f"🤖 ARM: Moving to deposit {deposit_id}")
                arm.go_to_deposit(deposit_id)
            except Exception as e:
                pass
                # print(f"🤖 ARM: Failed to move to deposit {deposit_id}: {e}")

            # Drop object
            try:
                # print(f"🤖 ARM: Dropping object at deposit {deposit_id}")
                arm.drop()
            except Exception as e:
                pass
                # print(f"🤖 ARM: Failed to drop object at deposit {deposit_id}: {e}")

            # UI feedback and complete sequence
            self.after(0, lambda: self.detail_lbl.config(text=f"Object dropped at deposit {deposit_id}! Sequence complete."))
            # print(f"🤖 ARM: Stage 2 complete - object dropped at deposit {deposit_id}")
            
            # Complete the arm sequence
            self.after(1500, self._complete_arm_sequence)
            
        except Exception as e:
            self.after(0, lambda: self.detail_lbl.config(text=f"Drop sequence error: {e}"))
            self.after(1500, self._complete_arm_sequence)

    def _advance_to_drop_stage(self):
        """Advance from pick stage to drop stage."""
        self._arm_stage = 'drop'
        self._stage_completed = False  # Reset for next MI detection
        self._update_ui_for_stage()
        # print(f"🎯 [PageMove] Advanced to drop stage - waiting for next MI detection")

    def _complete_arm_sequence(self):
        """Complete the arm sequence and transition to PageFinish."""
        self._arm_stage = 'complete'
        self._update_ui_for_stage()
        # print(f"🎯 [PageMove] Arm sequence complete - transitioning to PageFinish")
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
    
    # Step 2.4: Initialize MIManager with detection_queue for BCI integration
    import queue
    mi_detection_queue = queue.Queue()
    mi = MIManager()
    mi.attach_detection_queue(mi_detection_queue)
    mi.start()  # Start queue processing
    # print("🔧 [MAIN] MIManager initialized with detection_queue for BCI integration")
    # print(f"🔧 [MAIN] MIManager mode: {mi.get_mode()}")
    # print("🔧 [MAIN] MIManager queue processing started")

    app = App(arm=arm, p300=p300, mi=mi, conf=config)
    app.mainloop()
