import time
import logging
import os
from collections import deque
from typing import Optional, Deque, Dict, Any, List
try:
    import queue as pyqueue  # for typing / queue.Empty
except Exception:  # pragma: no cover
    pyqueue = None  # type: ignore
import queue as _queue

# Set logging level to INFO to see debug messages
# logging.basicConfig(level=# logging.INFO)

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
        # Confidence threshold (env override allowed)
        try:
            self.confidence_threshold = float(os.getenv('P300_CONF_THRESHOLD', '0.55'))  # Reduced from 0.70 to 0.55 for current ML model range
        except ValueError:
            self.confidence_threshold = 0.55
        self.target_rec_id = 0       # rectangle index that triggers stop
        self.accept_any_target = False  # when True, any positive detection stops (used for multi-choice selection)
        self.detection_queue = None  # external queue with model outputs
        self._events: Deque[Dict[str, Any]] = deque(maxlen=500)  # blink events history
        self.enable_blink = False
        self.current_stimulus_rect = None  # Track current blinking rectangle index
        self.stimulus_callback = None  # Callback to notify BCI manager of stimulus changes
        # --- Instrumentation additions ---
        self._detection_trigger_log: Deque[Dict[str, Any]] = deque(maxlen=200)
        self.stop_reason: Optional[str] = None  # set when stop() invoked
        self._stim_cycle_count: int = 0  # counts how many stimuli cycles executed (for timing analysis)
        # --- False positive & spam mitigation ---
        # Consecutive positive requirement (env: P300_REQUIRE_HITS)
        try:
            self.require_same_rect_hits: int = int(os.getenv('P300_REQUIRE_HITS', '1'))  # Single detection for immediate response
            if self.require_same_rect_hits < 1:
                self.require_same_rect_hits = 1
        except ValueError:
            self.require_same_rect_hits = 1
        self._last_positive_rect: Optional[int] = None
        self._last_positive_streak: int = 0
        
        # Enhanced timestamp-based validation
        self._current_stimulus_start_time: Optional[float] = None
        self._current_stimulus_rect_id: Optional[int] = None
        self._stimulus_window_duration = 3.0  # seconds - extended valid window after stimulus
        self.min_confidence_for_streak = 0.50  # Reduced from 0.60 to 0.50 to better match current ML model output range
        
        # Enhanced stimulus timing tracking
        self._stimulus_timing_log = []  # List of (start_time, end_time, rect_id) tuples
        self._max_timing_log = 50  # Keep last 50 stimulus timings
        
        # Detection history for analysis
        self._detection_history: List[Dict[str, Any]] = []
        self._max_history_size = 20
        # Deduplicate rapid identical committed detections (env: P300_DEDUP_INTERVAL seconds)
        try:
            self._dedup_min_interval = float(os.getenv('P300_DEDUP_INTERVAL', '0.25'))
        except ValueError:
            self._dedup_min_interval = 0.25
        self._last_committed_time: float = 0.0
        self._last_committed_rect: Optional[int] = None
        self._last_committed_conf: Optional[float] = None
        # Optional export path for detection trigger log (env: P300_DET_LOG_PATH). File or directory.
        self._det_log_path = os.getenv('P300_DET_LOG_PATH')

    def attach_detection_queue(self, detection_queue, latency_offset: Optional[float] = None, tolerance: Optional[float] = None, confidence_threshold: Optional[float] = None, result_callback=None, accept_any_target: Optional[bool] = None, stimulus_callback=None):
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
        # Optional callback to notify BCI manager of stimulus changes. Signature: fn(stimulus_rect:int)
        self.stimulus_callback = stimulus_callback

    def start(self, canvas, rec_ids, detection_queue=None, latency_offset: Optional[float] = None, tolerance: Optional[float] = None, confidence_threshold: Optional[float] = None, result_callback=None, accept_any_target: Optional[bool] = None, stimulus_callback=None, require_same_rect_hits: Optional[int] = None, flush_queue: bool = True):
        """Start blinking loop.

        Args:
            canvas: Tk canvas
            rec_ids: list of rectangle IDs
            detection_queue: queue from P300 model process (messages dict)
            latency_offset: override default latency compensation
            tolerance: override mapping tolerance window
            confidence_threshold: override prediction acceptance threshold
            stimulus_callback: callback to notify BCI manager of stimulus changes
        """
        if detection_queue is not None:
            self.attach_detection_queue(detection_queue, latency_offset, tolerance, confidence_threshold, result_callback, accept_any_target, stimulus_callback)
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
            if stimulus_callback is not None:
                self.stimulus_callback = stimulus_callback

        # Override consecutive-hit requirement if provided (takes precedence over env)
        if require_same_rect_hits is not None:
            try:
                r = int(require_same_rect_hits)
                if r >= 1:
                    self.require_same_rect_hits = r
            except Exception:
                pass

        self.canvas = canvas
        rec_ids_num = len(rec_ids)
        self.enable_blink = True

        # Optionally flush any stale detections left from previous page/run
        if flush_queue and self.detection_queue is not None:
            flushed = 0
            try:
                while True:
                    self.detection_queue.get_nowait()
                    flushed += 1
            except Exception:
                pass
            if flushed:
                # logging.info(f"P300Manager.start: Flushed {flushed} stale detection messages before run")
                pass

        if rec_ids_num < 1:
            # logging.error("The number of rectangles are under 1; invalid")
            return
        count = 0
        # logging.info(f"P300Manager.start: Beginning stimulus loop with {rec_ids_num} rectangles: {rec_ids}")
        
        # Clear stimulus timing log at start to ensure fresh tracking
        self._stimulus_timing_log.clear()
        # print(f"🔧 [P300MGR] Cleared stimulus timing log for fresh start")
        
        # Create randomized stimulus order to prevent position bias
        import random
        stimulus_order = list(range(rec_ids_num))
        
        while self.enable_blink:
            # Reshuffle every complete cycle to ensure true randomization
            if count % rec_ids_num == 0:
                random.shuffle(stimulus_order)
                # logging.info(f"P300Manager: New randomized stimulus order: {stimulus_order}")
            
            rec_idx = stimulus_order[count % rec_ids_num]
            rec_id = rec_ids[rec_idx]
            
            # logging.info(f"P300Manager: Stimulus cycle {count}: rect_idx={rec_idx}, rect_id={rec_id}")
            
            # Notify BCI manager about current stimulus
            self.current_stimulus_rect = rec_idx
            
            # Record precise stimulus timing for timestamp validation
            stimulus_start_time = time.time()  # Use time.time() to match ML model timestamps
            self._current_stimulus_start_time = stimulus_start_time
            self._current_stimulus_rect_id = rec_idx
            
            # logging.info(f"P300Manager: Stimulus started - rect_idx={rec_idx}, timestamp={stimulus_start_time:.6f}")
            # print(f"🎯 [P300MGR] Starting stimulus {rec_idx} at {stimulus_start_time:.6f}")
            
            if self.stimulus_callback:
                try:
                    # logging.info(f"P300Manager: Calling stimulus_callback with rect_idx={rec_idx}")
                    self.stimulus_callback(rec_idx)
                except Exception as e:
                    pass
                    # logging.debug(f"Stimulus callback error: {e}")
            else:
                pass
                # logging.warning("P300Manager: No stimulus_callback configured")
            
            # Provisional event (end will be filled after blink completes)
            evt_start = time.monotonic()
            event_ref = {
                'rec_idx': rec_idx,
                'rec_id': rec_id,
                'start': evt_start,
                'end': None,
                'stimulus_start_time': stimulus_start_time,  # Add wall-clock time for ML correlation
            }
            self._events.append(event_ref)
            self._blink(rec_id)
            
            # Record stimulus end time
            stimulus_end_time = time.time()
            event_ref['end'] = time.monotonic()
            event_ref['stimulus_end_time'] = stimulus_end_time
            
            # Add to timing log for validation - store both rect_idx and rec_id for proper matching
            self._stimulus_timing_log.append((stimulus_start_time, stimulus_end_time, rec_idx, rec_id))
            if len(self._stimulus_timing_log) > self._max_timing_log:
                self._stimulus_timing_log = self._stimulus_timing_log[-self._max_timing_log:]
            
            # print(f"🔧 [P300MGR] Added to timing log: start={stimulus_start_time:.6f}, end={stimulus_end_time:.6f}, rect_idx={rec_idx}, rec_id={rec_id}")
            # print(f"🔧 [P300MGR] Timing log now has {len(self._stimulus_timing_log)} entries")
            
            # print(f"🎯 [P300MGR] Completed stimulus {rec_idx} at {stimulus_end_time:.6f} (duration: {stimulus_end_time - stimulus_start_time:.3f}s)")
            
            self._stim_cycle_count += 1
            # Process any pending detections
            self._process_detections()
            if not self.enable_blink:
                break
            time.sleep(self.rec_stim_interval)
            count += 1
        # logging.info("P300Manager blinking loop exited")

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
            if self.stop_reason is None:
                self.stop_reason = 'manual_or_detection'
            # logging.info("P300Manager stopped - enable_blink set to False")
            # Export detection log if configured
            self._export_detection_log_safe()
        else:
            # logging.error("enable_blink is already false, but stop function is called")
            return

    def reset_state(self):
        """Reset all internal state to prepare for a fresh P300 run."""
        # logging.info("P300Manager: Resetting state for fresh run")
        
        # Stop any ongoing blinking
        self.enable_blink = False
        
        # Clear state variables
        self.current_stimulus_rect = None
        self.stop_reason = None
        self._stim_cycle_count = 0
        
        # Reset detection tracking
        self._last_positive_rect = None
        self._last_positive_streak = 0
        self._last_committed_time = 0.0
        self._last_committed_rect = None
        self._last_committed_conf = None
        
        # Reset enhanced timestamp tracking
        self._current_stimulus_start_time = None
        self._current_stimulus_rect_id = None
        
        # Clear enhanced stimulus timing log
        self._stimulus_timing_log.clear()
        
        # Clear detection history
        self._detection_history.clear()
        
        # Clear event and detection logs
        self._events.clear()
        self._detection_trigger_log.clear()
        
        # Clear any stale detections from queue
        if self.detection_queue is not None:
            flushed = 0
            try:
                while True:
                    self.detection_queue.get_nowait()
                    flushed += 1
            except Exception:
                pass
            if flushed > 0:
                pass
                # logging.info(f"P300Manager.reset_state: Flushed {flushed} stale detection messages")
        
        # logging.info("P300Manager: State reset complete")

    # -------------------- Detection Mapping --------------------
    def _process_detections(self):
        if not self.detection_queue:
            return
        # Drain queue non-blocking
        while True:
            try:
                # Prefer non-blocking get if available
                if hasattr(self.detection_queue, 'get_nowait'):
                    msg = self.detection_queue.get_nowait()
                else:
                    msg = self.detection_queue.get()
                # print(f"🔍 [P300MGR] Received message from detection_queue: {msg}")
            except (_queue.Empty, EOFError, OSError):
                # No data available or other queue-related benign error -> stop draining
                break
            except Exception as e:
                # Unexpected error while reading queue; log and stop draining to avoid crashing UI
                # logging.debug(f"Unexpected detection_queue error: {e}")
                break
            try:
                self._handle_detection_message(msg)
            except Exception as inner_err:
                pass
                # logging.debug(f"Detection handling error: {inner_err}")

    def _handle_detection_message(self, msg: Dict[str, Any]):
        """Enhanced detection handling with timestamp validation and multiple confirmation."""
        # print(f"🔍 [P300MGR] _handle_detection_message called: {msg}")
        # logging.info(f"Processing detection: {msg}")
        
        # Extract detection information
        detected_rect = msg.get('detected_rect', None)
        detection_timestamp = msg.get('timestamp', time.time())
        confidence = msg.get('confidence', msg.get('probability', 0.0))
        prediction = msg.get('prediction')
        
        # Add to detection history
        self._detection_history.append({
            'timestamp': detection_timestamp,
            'rect': detected_rect,
            'confidence': confidence,
            'prediction': prediction
        })
        if len(self._detection_history) > self._max_history_size:
            self._detection_history = self._detection_history[-self._max_history_size:]
        
        if detected_rect is not None:
            # Enhanced timestamp-based validation
            is_valid_timing = self._validate_detection_timing(detection_timestamp, detected_rect)
            is_positive = (prediction == 1 and confidence >= self.confidence_threshold) or (confidence >= self.confidence_threshold and prediction is None)
            
            # print(f"🔍 [P300MGR] Enhanced detection validation:")
            # print(f"🔍 [P300MGR]   rect={detected_rect}, confidence={confidence:.3f}, threshold={self.confidence_threshold}")
            # print(f"🔍 [P300MGR]   is_positive={is_positive}, valid_timing={is_valid_timing}")
            # print(f"🔍 [P300MGR]   current_stimulus_rect={self._current_stimulus_rect_id}, stimulus_time={self._current_stimulus_start_time}")
            
            # logging.info(f"Enhanced detection: rect={detected_rect}, is_positive={is_positive}, valid_timing={is_valid_timing}")
            
            # Log every detection evaluation for audit trail
            self._detection_trigger_log.append({
                'ts': time.time(),
                'cycle': self._stim_cycle_count,
                'rect': detected_rect,
                'conf': confidence,
                'pred': prediction,
                'thr': self.confidence_threshold,
                'positive': is_positive,
                'valid_timing': is_valid_timing,
                'stimulus_rect': self._current_stimulus_rect_id,
                'time_diff': detection_timestamp - (self._current_stimulus_start_time or 0)
            })
            
            # Only process if timing is valid and detection is positive
            if is_positive and is_valid_timing:
                # Enhanced streak validation with minimum confidence
                if confidence >= self.min_confidence_for_streak:
                    if self._last_positive_rect == detected_rect:
                        self._last_positive_streak += 1
                    else:
                        self._last_positive_rect = detected_rect
                        self._last_positive_streak = 1
                    
                    # print(f"🔍 [P300MGR] Enhanced streak update: rect={detected_rect} streak={self._last_positive_streak}/{self.require_same_rect_hits} (conf={confidence:.3f}>={self.min_confidence_for_streak})")
                else:
                    # print(f"🔍 [P300MGR] Detection ignored: confidence {confidence:.3f} below streak minimum {self.min_confidence_for_streak}")
                    return
                
                # Check if we have enough confirmations
                if (detected_rect == self.target_rec_id or self.accept_any_target) and self._last_positive_streak >= self.require_same_rect_hits:
                    now = time.time()
                    # Suppress duplicate if same rect+conf committed very recently
                    if (self._last_committed_rect == detected_rect and
                            self._last_committed_conf is not None and
                            abs(self._last_committed_conf - confidence) < 1e-9 and
                            (now - self._last_committed_time) < self._dedup_min_interval):
                            pass
                        # print(f"🔍 [P300MGR] Duplicate committed detection suppressed (rect={detected_rect})")
                    else:
                        # print(f"🔍 [P300MGR] ✅ CONFIRMED DETECTION! target_rec_id={self.target_rec_id}, accept_any_target={self.accept_any_target}")
                        # print(f"🔍 [P300MGR] Final validation: {self._last_positive_streak} confirmations for rect={detected_rect}")
                        # logging.info(f"Confirmed detection: rectangle {detected_rect} detected with {self._last_positive_streak} confirmations (confidence={confidence:.3f}). Stopping.")
                        
                        if os.getenv('P300_DEBUG_FORCE_NO_DETECTION', 'false').lower() == 'true':
                            # print("⚠️ [P300MGR] DEBUG_FORCE_NO_DETECTION active -> not stopping despite positive detection")
                            pass
                        else:
                            self.stop_reason = f'confirmed_detection(rect={detected_rect}, conf={confidence:.3f}, confirmations={self._last_positive_streak}, cycle={self._stim_cycle_count})'
                        
                        try:
                            if getattr(self, '_result_callback', None):
                                # print(f"🔍 [P300MGR] Calling result_callback({detected_rect}, {confidence})")
                                self._result_callback(detected_rect, confidence)
                        except Exception:
                            pass
                        
                        self._last_committed_time = now
                        self._last_committed_rect = detected_rect
                        self._last_committed_conf = confidence
                        
                        if os.getenv('P300_DEBUG_FORCE_NO_DETECTION', 'false').lower() != 'true':
                            self.stop()
                else:
                    # print(f"🔍 [P300MGR] ⏳ Waiting for more confirmations: {self._last_positive_streak}/{self.require_same_rect_hits} for rect={detected_rect}")
                    pass
            else:
                if not is_valid_timing:
                    # print(f"🔍 [P300MGR] ❌ Detection REJECTED - invalid timing (detection for rect {detected_rect} outside stimulus window)")
                    pass
                else:
                    # print(f"🔍 [P300MGR] ❌ Detection ignored - not positive or low confidence")
                    pass
                # logging.info("Detection ignored: invalid timing, not target, or low confidence")
            return

        # Legacy fallback for event-based processing (keeping existing logic)
        if not self._events:
            # logging.info("No events to map detection to")
            return
        
        # [Rest of existing event-based processing...]
        # (keeping original implementation as fallback)
        ts = msg.get('timestamp', time.time())
        if not hasattr(self, '_wall_clock_offset'):
            self._wall_clock_offset = time.time() - time.monotonic()
        adjusted_wall_ts = ts - self.latency_offset
        target_event = None
        now_mono = time.monotonic()
        for ev in reversed(self._events):
            ev_start_wall = ev['start'] + self._wall_clock_offset - self.tolerance
            ev_end_mono = ev['end'] if ev['end'] is not None else now_mono
            ev_end_wall = ev_end_mono + self._wall_clock_offset + self.tolerance
            # logging.debug(f"Checking event {ev['rec_idx']}: {ev_start_wall:.3f} <= {adjusted_wall_ts:.3f} <= {ev_end_wall:.3f}")
            if ev_start_wall <= adjusted_wall_ts <= ev_end_wall:
                target_event = ev
                # logging.info(f"Mapped detection to event: rec_idx={ev['rec_idx']}")
                break
        if target_event is None:
            # logging.info(f"Detection timestamp {adjusted_wall_ts:.3f} did not map to any event")
            return
        
        prediction = msg.get('prediction')
        confidence = msg.get('confidence', msg.get('probability', 0.0))
        is_positive = False
        if prediction is not None:
            is_positive = (prediction == 1 and confidence >= self.confidence_threshold)
        else:
            is_positive = confidence >= self.confidence_threshold

        # logging.info(f"Detection result: is_positive={is_positive}, target_rect={target_event['rec_idx']}, target_rec_id={self.target_rec_id}")
        if is_positive and (target_event['rec_idx'] == self.target_rec_id or self.accept_any_target):
            # logging.info(f"P300 rectangle {target_event['rec_idx']} detected (confidence={confidence:.3f}). Stopping.")
            try:
                if getattr(self, '_result_callback', None):
                    self._result_callback(target_event['rec_idx'], confidence)
            except Exception:
                pass
            self.stop()
        else:
            # logging.info(f"Detection ignored: not target rectangle or insufficient confidence")
            pass

    def _validate_detection_timing(self, detection_timestamp: float, detected_rect: int) -> bool:
        """Enhanced validation of detection timing against stimulus history."""
        # print(f"🔍 [P300MGR] Timing validation called: timestamp={detection_timestamp:.6f}, detected_rect={detected_rect}")
        # print(f"🔍 [P300MGR] Current timing log size: {len(self._stimulus_timing_log)}")
        
        if not self._stimulus_timing_log:
            # print(f"🔍 [P300MGR] Timing validation: No stimulus timing log available")
            return False
        
        # Debug: show all entries in timing log
        for i, entry in enumerate(self._stimulus_timing_log):
            if len(entry) == 4:
                start_time, end_time, rect_idx, rec_id = entry
                # print(f"🔍 [P300MGR] Timing log[{i}]: start={start_time:.6f}, end={end_time:.6f}, rect_idx={rect_idx}, rec_id={rec_id}")
            else:
                # print(f"🔍 [P300MGR] Timing log[{i}]: {entry}")
                pass

        # Find matching stimulus periods for the detected rectangle
        # detected_rect should match either rect_idx (index) or rec_id (actual rectangle ID)
        valid_periods = []
        for entry in self._stimulus_timing_log:
            if len(entry) == 4:  # New format: (start_time, end_time, rect_idx, rec_id)
                start_time, end_time, rect_idx, rec_id = entry
                # Match either by index or by actual rectangle ID
                if rect_idx == detected_rect or rec_id == detected_rect:
                    # Extend valid period with tolerance
                    valid_start = start_time - self.tolerance
                    valid_end = end_time + self._stimulus_window_duration
                    valid_periods.append((valid_start, valid_end, start_time, end_time))
            else:  # Legacy format: (start_time, end_time, rect_idx)
                start_time, end_time, rect_idx = entry
                if rect_idx == detected_rect:
                    # Extend valid period with tolerance
                    valid_start = start_time - self.tolerance
                    valid_end = end_time + self._stimulus_window_duration
                    valid_periods.append((valid_start, valid_end, start_time, end_time))
        
        if not valid_periods:
            # print(f"🔍 [P300MGR] Timing validation: No stimulus history found for rect {detected_rect}")
            return False
        
        # Check if detection timestamp falls within any valid period
        for valid_start, valid_end, original_start, original_end in valid_periods:
            if valid_start <= detection_timestamp <= valid_end:
                time_from_start = detection_timestamp - original_start
                time_from_end = detection_timestamp - original_end
                # print(f"✅ [P300MGR] Timing validation PASSED:")
                # print(f"✅ [P300MGR]   Detection at {detection_timestamp:.6f} is valid for rect {detected_rect}")
                # print(f"✅ [P300MGR]   Time from stimulus start: {time_from_start:.3f}s")
                # print(f"✅ [P300MGR]   Time from stimulus end: {time_from_end:.3f}s")
                return True
        
        # Show debugging info for failed validation
        # print(f"❌ [P300MGR] Timing validation FAILED for rect {detected_rect}:")
        # print(f"❌ [P300MGR]   Detection timestamp: {detection_timestamp:.6f}")
        # print(f"❌ [P300MGR]   Valid periods for rect {detected_rect}:")
        for i, (valid_start, valid_end, orig_start, orig_end) in enumerate(valid_periods):
            # print(f"❌ [P300MGR]     Period {i+1}: {valid_start:.6f} - {valid_end:.6f} (original: {orig_start:.6f} - {orig_end:.6f})")
            pass
        
        return False

    # --------------- Utility / Export ---------------
    def _export_detection_log_safe(self):
        if not getattr(self, '_det_log_path', None) or not self._detection_trigger_log:
            return
        try:
            import json, pathlib
            p = pathlib.Path(self._det_log_path)
            if p.is_dir():
                p = p / f"p300_detlog_{int(time.time())}.jsonl"
            if not p.parent.exists():
                return
            with p.open('w', encoding='utf-8') as f:
                for rec in list(self._detection_trigger_log):
                    f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            # logging.info(f"P300Manager exported detection log -> {p}")
        except Exception as e:
            # logging.debug(f"Failed to export detection log: {e}")
            pass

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
    def __init__(self, threshold: float = None):
        # Allow MI confidence threshold override via environment variable
        if threshold is None:
            try:
                # Configure here to change the MI confidence threshold
                self.threshold = float(os.getenv('MI_CONF_THRESHOLD', '0.3'))  # Default 0.1 for poor MI model performance
            except ValueError:
                self.threshold = 0.1
        else:
            self.threshold = threshold
        
        # print(f"🔧 [MIManager] Initialized with confidence threshold: {self.threshold}")
        # logging.info(f"MIManager initialized with threshold={self.threshold}")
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
        
        # New detection_queue functionality (similar to P300Manager)
        self.detection_queue = None  # external queue with MI model outputs
        self.detection_mode = 'polling'  # 'polling' (original) or 'queue' (BCI integrated)
        self._detection_callback = None  # callback for detection_queue mode
        
        # Detection queue processing state
        self._queue_processing_active = False
        self._queue_thread = None

    # ---------------- Public API ----------------
    def attach_detection_queue(self, detection_queue, result_callback=None):
        """Attach detection queue for BCI integration mode (similar to P300Manager).
        
        Args:
            detection_queue: Queue providing MI model outputs from BCI system
            result_callback: fn(detected: bool, confidence: float, timestamp: float) on detection
        """
        self.detection_queue = detection_queue
        self._detection_callback = result_callback
        self.detection_mode = 'queue'
        # logging.info(f"MIManager: Attached detection queue, switched to queue mode")
        # print(f"🔧 [MIManager] Attached detection queue, mode=queue")
    
    def switch_to_polling_mode(self):
        """Switch back to original polling mode."""
        self.detection_mode = 'polling'
        self.detection_queue = None
        self._detection_callback = None
        # logging.info(f"MIManager: Switched to polling mode")
        # print(f"🔧 [MIManager] Switched to polling mode")

    def start(self, input_queue=None, result_callback=None, poll_interval: float = 0.1):
        """Start MI detection in the current mode.

        Args:
            input_queue: Queue providing MI model outputs (polling mode only)
            result_callback: fn(detected: bool, confidence: float, timestamp: float) on detection
            poll_interval: Sleep interval between queue polls in seconds (polling mode only)
        """
        if self._running:
            # logging.warning("MIManager.start called while already running")
            return
        
        self._running = True
        
        if self.detection_mode == 'queue' and self.detection_queue:
            # Queue mode: process detection_queue
            self._detection_callback = result_callback or self._detection_callback
            self._queue_processing_active = True
            import threading
            self._queue_thread = threading.Thread(target=self._process_detection_queue, daemon=True)
            self._queue_thread.start()
            # logging.info("MIManager started in queue mode")
            # print(f"🔧 [MIManager] Started in queue mode with detection_queue")
        else:
            # Polling mode: original behavior
            self.detection_mode = 'polling'
            self._input_queue = input_queue
            self._result_callback = result_callback
            import threading
            self._thread = threading.Thread(target=self._loop, args=(poll_interval,), daemon=True)
            self._thread.start()
            # logging.info("MIManager started in polling mode")
            # print(f"🔧 [MIManager] Started in polling mode with input_queue")

    def stop(self, wait: bool = False):
        """Stop the MI detection processing.

        Args:
            wait: If True, join the background thread(s).
        """
        if not self._running:
            # logging.info("MIManager.stop called but manager not running")
            return
        
        self._running = False
        self._queue_processing_active = False
        
        # Stop polling mode thread
        if wait and self._thread:
            try:
                self._thread.join(timeout=2)
            except Exception:
                pass
        
        # Stop queue mode thread
        if wait and self._queue_thread:
            try:
                self._queue_thread.join(timeout=2)
            except Exception:
                pass
                
        # logging.info("MIManager stopped")
        # print(f"🔧 [MIManager] Stopped (mode={self.detection_mode})")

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
        if self.detection_mode == 'queue' and self.detection_queue:
            # In queue mode, add to detection_queue
            self.detection_queue.put(value)
        else:
            # In polling mode, use original behavior
            self._handle_message(value)
    
    def get_mode(self):
        """Get current operation mode for debugging."""
        return self.detection_mode
    
    def is_queue_mode_active(self):
        """Check if queue mode is active."""
        return (self.detection_mode == 'queue' and 
                self.detection_queue is not None and 
                self._queue_processing_active)
    
    def set_detection_callback(self, callback):
        """Set detection callback for queue mode.
        
        Args:
            callback: fn(detected: bool, confidence: float, timestamp: float) called on MI detection
        """
        if self.detection_mode == 'queue':
            self._detection_callback = callback
            # logging.info("MIManager: Detection callback set for queue mode")
            # print(f"🔧 [MIManager] Detection callback set for queue mode")
        else:
            # logging.warning("MIManager: Cannot set detection callback - not in queue mode")
            # print(f"🚨 [MIManager] Cannot set detection callback: not in queue mode (current: {self.detection_mode})")
            pass

    # ---------------- Internal ----------------
    def _process_detection_queue(self):
        """Process detection queue in queue mode (similar to P300Manager)."""
        # logging.info("MIManager: Detection queue processing thread started")
        # print(f"🔧 [MIManager] Detection queue processing thread started")
        
        while self._running and self._queue_processing_active:
            try:
                if self.detection_queue:
                    self._drain_detection_queue()
                time.sleep(0.01)  # Small sleep to prevent high CPU usage
            except Exception as e:
                # logging.error(f"MIManager detection queue processing error: {e}")
                # print(f"❌ [MIManager] Detection queue processing error: {e}")
                time.sleep(0.1)
        
        # logging.info("MIManager: Detection queue processing thread stopped")
        # print(f"🔧 [MIManager] Detection queue processing thread stopped")
    
    def _drain_detection_queue(self):
        """Drain all messages from detection queue non-blocking."""
        if not self.detection_queue:
            return
            
        # Process all available messages
        while True:
            try:
                # Prefer non-blocking get if available
                if hasattr(self.detection_queue, 'get_nowait'):
                    msg = self.detection_queue.get_nowait()
                else:
                    msg = self.detection_queue.get(block=False)
                # print(f"🔍 [MIManager] Received message from detection_queue: {msg}")
                self._handle_detection_message(msg)
            except:
                # No more messages available
                break
    
    def _handle_detection_message(self, msg):
        """Handle detection message from BCI system."""
        try:
            # print(f"🔍 [MIManager] Processing detection message: {msg}")
            
            # Extract MI detection information
            confidence = msg.get('confidence', msg.get('prob', 0.0))
            prediction = msg.get('prediction')
            class_name = msg.get('class_name', 'unknown')
            timestamp = msg.get('timestamp', time.time())
            
            # Determine if detected based on confidence threshold AND prediction
            detected = False
            if prediction is not None:
                # Special handling for poor MI model: prediction 0.5 might indicate MI_GRASP
                # Accept prediction >= 0.5 as positive MI detection
                detected = (float(prediction) >= 0.5) and float(confidence) >= self.threshold
                # print(f"🔍 [MIManager] Prediction-based detection: prediction={prediction} >= 0.5 = {float(prediction) >= 0.5}, confidence={confidence} >= {self.threshold} = {float(confidence) >= self.threshold}")
            else:
                # Fall back to confidence threshold only
                detected = float(confidence) >= self.threshold
                # print(f"🔍 [MIManager] Confidence-based detection: confidence={confidence} >= {self.threshold} = {detected}")
            
            # Additional fallback: if confidence is 0 but prediction is 0.5, still consider it a weak positive
            if not detected and float(confidence) == 0.0 and prediction == 0.5:
                detected = True
                # print(f"🔍 [MIManager] Fallback detection: prediction=0.5 with confidence=0.0 accepted as weak positive")
            
            # print(f"🎯 [MIManager] MI detection: detected={detected}, confidence={confidence:.3f}, threshold={self.threshold}, prediction={prediction}")
            
            # Store latest result (for compatibility)
            record = {
                'timestamp': timestamp,
                'detected': detected,
                'confidence': confidence,
                'class_name': class_name
            }
            
            if self._lock:
                with self._lock:
                    self._latest = record
            else:
                self._latest = record
            
            # Call detection callback if positive detection
            if detected and self._detection_callback:
                try:
                    self._detection_callback(True, confidence, timestamp)
                    # print(f"✅ [MIManager] Called detection callback for positive detection")
                except Exception as e:
                    # logging.error(f"MIManager detection callback error: {e}")
                    # print(f"❌ [MIManager] Detection callback error: {e}")
                    pass
            
            # logging.info(f"MIManager detection processed -> detected={detected} conf={confidence:.3f}")
            
        except Exception as e:
            # logging.error(f"MIManager _handle_detection_message error: {e}")
            # print(f"❌ [MIManager] Message handling error: {e}")
            pass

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
            # logging.debug(f"MIManager received unsupported message type: {type(msg)}")
            return

        if prob is None:
            # logging.debug(f"MIManager could not derive probability from message: {msg}")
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

        # logging.info(f"MIManager msg processed -> detected={detected} conf={record['confidence']:.3f}")