import time
import logging
from collections import deque
from typing import Optional, Deque, Dict, Any
try:
    import queue as pyqueue  # for typing / queue.Empty
except Exception:  # pragma: no cover
    pyqueue = None  # type: ignore

# Set logging level to INFO to see debug messages
logging.basicConfig(level=logging.INFO)

class P300Manager:
    """
    Manages the blinking of rectangles and checking the p300_queue from the P300 model process.
    It doesn't care about the rectangle positions, but the rectangle objects passed as rec_ids.
    """
    def __init__(self, config=None):
        self.config = config
        if config:
            self.rec_stim_color = config.P300.rec_stim_color
            self.rec_basic_color = config.P300.rec_basic_color
            self.rec_stim_duration = config.P300.rec_stim_duration  # seconds each stimulus (entire blink block)
            self.rec_stim_interval = config.P300.rec_stim_interval  # pause between stimuli
            self.rec_blink_speed = config.P300.rec_blink_speed      # inner on/off toggle speed
                # Detection / mapping parameters (can be overridden at start)
        self.latency_offset = 0.0    # seconds to subtract from model timestamp to approximate stimulus onset
        self.tolerance = 5.0         # seconds window expansion on both sides (very generous for rec_stim_interval)
        self.confidence_threshold = 0.70
        self.target_rec_id = 0       # rectangle index that triggers stop
        self.accept_any_target = False  # when True, any positive detection stops (used for multi-choice selection)
        self.detection_queue = None  # external queue with model outputs
        self._events: Deque[Dict[str, Any]] = deque(maxlen=500)  # blink events history
        self.enable_blink = False

    def attach_detection_queue(self, detection_queue, latency_offset: Optional[float] = None, tolerance: Optional[float] = None, confidence_threshold: Optional[float] = None, result_callback=None, accept_any_target: Optional[bool] = None):
        """Attach (or re-attach) the model prediction queue and optionally tune timing params."""
        self.detection_queue = detection_queue
        if latency_offset is not None:
            self.latency_offset = latency_offset
        if tolerance is not None:
            self.tolerance = tolerance
        if confidence_threshold is not None:
            self.confidence_threshold = confidence_threshold
        if accept_any_target is not None:
            self.accept_any_target = accept_any_target
        # Optional callback invoked on positive detections. Signature: fn(detected_rect:int, confidence:float)
        self._result_callback = result_callback

    def start(self, canvas, rec_ids, detection_queue=None, latency_offset: Optional[float] = None, tolerance: Optional[float] = None, confidence_threshold: Optional[float] = None, result_callback=None, accept_any_target: Optional[bool] = None):
        """Start blinking loop.

        Args:
            canvas: Tk canvas
            rec_ids: list of rectangle IDs
            detection_queue: queue from P300 model process (messages dict)
            latency_offset: override default latency compensation
            tolerance: override mapping tolerance window
            confidence_threshold: override prediction acceptance threshold
        """
        if detection_queue is not None:
            self.attach_detection_queue(detection_queue, latency_offset, tolerance, confidence_threshold, result_callback, accept_any_target)
        else:
            # still allow override if explicitly provided without queue (for testing)
            if latency_offset is not None:
                self.latency_offset = latency_offset
            if tolerance is not None:
                self.tolerance = tolerance
            if confidence_threshold is not None:
                self.confidence_threshold = confidence_threshold
            if accept_any_target is not None:
                self.accept_any_target = accept_any_target

        self.canvas = canvas
        rec_ids_num = len(rec_ids)
        self.enable_blink = True

        if rec_ids_num < 1:
            logging.error("The number of rectangles are under 1; invalid")
            return
        count = 0
        while self.enable_blink:
            rec_idx = count % rec_ids_num
            rec_id = rec_ids[rec_idx]
            # Provisional event (end will be filled after blink completes)
            evt_start = time.monotonic()
            event_ref = {
                'rec_idx': rec_idx,
                'rec_id': rec_id,
                'start': evt_start,
                'end': None,
            }
            self._events.append(event_ref)
            self._blink(rec_id)
            event_ref['end'] = time.monotonic()
            # Process any pending detections
            self._process_detections()
            if not self.enable_blink:
                break
            time.sleep(self.rec_stim_interval)
            count += 1
        logging.info("P300Manager blinking loop exited")

    def _blink(self, rec_id):
        start = time.monotonic()
        while self.enable_blink and (time.monotonic() - start) < self.rec_stim_duration:
            # Schedule color changes on Tk main loop to keep thread-safe
            try:
                self.canvas.after(0, lambda r=rec_id, c=self.rec_stim_color: self.canvas.itemconfig(r, fill=c))
            except Exception:
                pass
            time.sleep(self.rec_blink_speed)
            if not self.enable_blink:
                break
            try:
                self.canvas.after(0, lambda r=rec_id, c=self.rec_basic_color: self.canvas.itemconfig(r, fill=c))
            except Exception:
                pass
            time.sleep(self.rec_blink_speed)
            # Drain detections during blinking to reduce latency
            self._process_detections()
    
    def stop(self):
        if self.enable_blink:
            self.enable_blink = False
            logging.info("P300Manager stopped - enable_blink set to False")
        else:
            logging.error("enable_blink is already false, but stop function is called")
            return

    # -------------------- Detection Mapping --------------------
    def _process_detections(self):
        if not self.detection_queue:
            return
        # Drain queue non-blocking
        while True:
            try:
                msg = self.detection_queue.get_nowait()
            except Exception as e:  # queue.Empty or others
                break
            try:
                self._handle_detection_message(msg)
            except Exception as inner_err:
                logging.debug(f"Detection handling error: {inner_err}")

    def _handle_detection_message(self, msg: Dict[str, Any]):
        """Map a model prediction message to a blink event and act if target detected."""
        logging.info(f"Processing detection: {msg}")
        # If model includes the detected rectangle index directly, prefer that (more robust)
        detected_rect = msg.get('detected_rect', None)
        if detected_rect is not None:
            confidence = msg.get('confidence', msg.get('probability', 0.0))
            is_positive = (msg.get('prediction') == 1 and confidence >= self.confidence_threshold) or (confidence >= self.confidence_threshold and msg.get('prediction') is None)
            logging.info(f"Direct-detected rect={detected_rect}, is_positive={is_positive}")
            if is_positive and (detected_rect == self.target_rec_id or self.accept_any_target):
                logging.info(f"Direct detection: rectangle {detected_rect} detected (confidence={confidence:.3f}). Stopping.")
                # fire callback if provided
                try:
                    if getattr(self, '_result_callback', None):
                        self._result_callback(detected_rect, confidence)
                except Exception:
                    pass
                self.stop()
            else:
                logging.info("Direct detection ignored: not target or low confidence")
            return

        if not self._events:
            logging.info("No events to map detection to")
            return
        ts = msg.get('timestamp', time.time())
        # Distinguish between time.time() vs time.monotonic() domains: assume timestamp from model uses time.time()
        # We'll convert event times to a parallel wall-clock reference by computing offset once.
        # Simplify: maintain a wall_clock_offset = time.time() - time.monotonic() at first use.
        if not hasattr(self, '_wall_clock_offset'):
            self._wall_clock_offset = time.time() - time.monotonic()
        # Adjust timestamp backward by latency_offset
        adjusted_wall_ts = ts - self.latency_offset
        # Convert events to wall clock domain for comparison
        target_event = None
        now_mono = time.monotonic()
        for ev in reversed(self._events):  # newest first
            ev_start_wall = ev['start'] + self._wall_clock_offset - self.tolerance
            ev_end_mono = ev['end'] if ev['end'] is not None else now_mono
            ev_end_wall = ev_end_mono + self._wall_clock_offset + self.tolerance
            logging.debug(f"Checking event {ev['rec_idx']}: {ev_start_wall:.3f} <= {adjusted_wall_ts:.3f} <= {ev_end_wall:.3f}")
            if ev_start_wall <= adjusted_wall_ts <= ev_end_wall:
                target_event = ev
                logging.info(f"Mapped detection to event: rec_idx={ev['rec_idx']}")
                break
        if target_event is None:
            logging.info(f"Detection timestamp {adjusted_wall_ts:.3f} did not map to any event")
            return
    # Determine positive detection
        prediction = msg.get('prediction')  # assume 1 indicates target
        confidence = msg.get('confidence', msg.get('probability', 0.0))
        is_positive = False
        if prediction is not None:
            is_positive = (prediction == 1 and confidence >= self.confidence_threshold)
        else:
            # fallback purely on confidence
            is_positive = confidence >= self.confidence_threshold

        logging.info(f"Detection result: is_positive={is_positive}, target_rect={target_event['rec_idx']}, target_rec_id={self.target_rec_id}")
        if is_positive and (target_event['rec_idx'] == self.target_rec_id or self.accept_any_target):
            logging.info(f"P300 rectangle {target_event['rec_idx']} detected (confidence={confidence:.3f}). Stopping.")
            try:
                if getattr(self, '_result_callback', None):
                    self._result_callback(target_event['rec_idx'], confidence)
            except Exception:
                pass
            self.stop()
        else:
            logging.info(f"Detection ignored: not target rectangle or insufficient confidence")

class MIManager:
    """
    Simple Motor Imagery (MI) manager.

    Responsibilities (minimal initial implementation):
    - Poll an input queue (or accept manual feeds) for MI classifier outputs.
    - Each message should contain either:
        * {'prob': float}  -- probability of right-hand imagery
        * {'prediction': 0/1, 'confidence': float}
      If only a raw float is provided (legacy), it's treated as probability.
    - Apply a threshold; if probability/confidence >= threshold => detection=True.
    - Keep the latest detection result accessible via pop().
    - Invoke optional callback on positive detection.

    NOTE: This is a scaffold. Replace polling logic or message schema as the real
    MI model process becomes available.
    """
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self._running = False
        self._input_queue = None  # external queue (e.g., multiprocessing.Queue)
        self._thread = None
        self._lock = None
        try:
            import threading as _threading
            self._lock = _threading.Lock()
        except Exception:
            self._lock = None
        self._latest = None  # {'timestamp': float, 'detected': bool, 'confidence': float}
        self._result_callback = None

    # ---------------- Public API ----------------
    def start(self, input_queue=None, result_callback=None, poll_interval: float = 0.1):
        """Start polling loop in a background thread.

        Args:
            input_queue: Queue providing MI model outputs (optional). If None, you can call feed().
            result_callback: fn(detected: bool, confidence: float, timestamp: float) on positive detection.
            poll_interval: Sleep interval between queue polls in seconds.
        """
        if self._running:
            logging.warning("MIManager.start called while already running")
            return
        self._running = True
        self._input_queue = input_queue
        self._result_callback = result_callback
        import threading
        self._thread = threading.Thread(target=self._loop, args=(poll_interval,), daemon=True)
        self._thread.start()
        logging.info("MIManager started")

    def stop(self, wait: bool = False):
        """Stop the polling loop.

        Args:
            wait: If True, join the background thread.
        """
        if not self._running:
            logging.info("MIManager.stop called but manager not running")
            return
        self._running = False
        if wait and self._thread:
            try:
                self._thread.join(timeout=2)
            except Exception:
                pass
        logging.info("MIManager stopped")

    def pop(self):
        """Return and clear the latest detection record.

        Returns:
            dict or None: {'timestamp': float, 'detected': bool, 'confidence': float}
        """
        if self._lock:
            with self._lock:
                rec = self._latest
                self._latest = None
                return rec
        rec = self._latest
        self._latest = None
        return rec

    def feed(self, value):
        """Manually feed a value/message (for tests when no queue provided)."""
        self._handle_message(value)

    # ---------------- Internal ----------------
    def _loop(self, poll_interval: float):
        while self._running:
            if self._input_queue is not None:
                try:
                    msg = self._input_queue.get_nowait()
                    self._handle_message(msg)
                except Exception:
                    pass
            time.sleep(poll_interval)

    def _handle_message(self, msg):
        """Normalize and evaluate a message into a detection decision."""
        ts = time.time()
        prob = None
        conf = None
        detected = False

        # Accept raw float
        if isinstance(msg, (int, float)):
            prob = float(msg)
            conf = prob
        elif isinstance(msg, dict):
            if 'prob' in msg:
                prob = float(msg['prob'])
                conf = prob
            elif 'confidence' in msg:
                conf = float(msg['confidence'])
                if 'prediction' in msg and msg['prediction'] in (0, 1):
                    prob = conf if msg['prediction'] == 1 else 1.0 - conf
                else:
                    prob = conf
            elif 'prediction' in msg:
                # Only prediction bit provided; treat as binary 0/1 with neutral confidence
                pred = int(msg['prediction'])
                prob = 1.0 if pred == 1 else 0.0
                conf = prob
        else:
            logging.debug(f"MIManager received unsupported message type: {type(msg)}")
            return

        if prob is None:
            logging.debug(f"MIManager could not derive probability from message: {msg}")
            return

        detected = (prob >= self.threshold)
        record = {'timestamp': ts, 'detected': detected, 'confidence': conf if conf is not None else prob}
        if self._lock:
            with self._lock:
                self._latest = record
        else:
            self._latest = record

        if detected and self._result_callback:
            try:
                self._result_callback(True, record['confidence'], ts)
            except Exception:
                pass

        logging.info(f"MIManager msg processed -> detected={detected} conf={record['confidence']:.3f}")