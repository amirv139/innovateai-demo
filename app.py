"""
InnovateAI
Main Streamlit Application
"""

import streamlit as st
from PIL import Image
import io
import re
import os
import numpy as np
import cv2
from openai import OpenAI
from svgpathtools import parse_path, svg2paths2
from xml.etree import ElementTree as ET
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import serial
import serial.tools.list_ports
import time
import threading

# ============================================================
# PAGE CONFIGURATION - Must be the first Streamlit command!
# ============================================================
st.set_page_config(
    page_title="InnovateAI - CNC CAM System",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ============================================================
# USB CAMERA FUNCTIONS
# These functions handle capturing and displaying video from USB cameras
# ============================================================


def list_available_cameras(max_cameras: int = 5) -> list:
    """
    Find all available USB cameras connected to the system.

    HOW IT WORKS:
    We try to open camera indices 0, 1, 2, etc. and see which ones
    actually connect. USB cameras are assigned index numbers by the OS.

    Args:
        max_cameras: Maximum number of camera indices to check

    Returns:
        List of available camera indices (e.g., [0, 1])
    """
    available = []

    for i in range(max_cameras):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            # Camera exists at this index
            ret, _ = cap.read()
            if ret:
                available.append(i)
            cap.release()

    return available


def get_camera_info(camera_index: int) -> dict:
    """
    Get information about a specific camera.

    Args:
        camera_index: The camera index (0, 1, 2, etc.)

    Returns:
        Dictionary with camera properties
    """
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        return None

    info = {
        'index': camera_index,
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'fps': cap.get(cv2.CAP_PROP_FPS),
    }

    cap.release()
    return info


class CameraStream:
    """
    Manages a USB camera stream with start/stop functionality.

    HOW THE CAMERA LOOP WORKS:

    1. OPEN CAMERA
       cv2.VideoCapture(0) opens camera at index 0

    2. READ FRAMES IN A LOOP
       while running:
           ret, frame = cap.read()  # Grab one frame
           # ret = True if successful, False if error
           # frame = numpy array of pixel values (height x width x 3 colors)

    3. CONVERT FOR DISPLAY
       OpenCV uses BGR color order, but Streamlit needs RGB
       frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    4. DISPLAY IN STREAMLIT
       Use st.image() with a placeholder that we update each frame
       placeholder.image(frame_rgb)

    5. RELEASE WHEN DONE
       cap.release()  # Free the camera for other programs
    """

    def __init__(self, camera_index: int = 0):
        self.camera_index = camera_index
        self.cap = None
        self.is_running = False
        self.current_frame = None
        self.frame_count = 0

    def start(self) -> bool:
        """
        Start capturing from the camera.

        Returns:
            True if camera opened successfully
        """
        self.cap = cv2.VideoCapture(self.camera_index)

        if not self.cap.isOpened():
            return False

        # Set resolution (optional - adjust for your camera)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.is_running = True
        return True

    def read_frame(self) -> tuple:
        """
        Read a single frame from the camera.

        HOW FRAME READING WORKS:
        1. cap.read() grabs the next frame from the camera buffer
        2. Returns (success, frame) tuple
        3. Frame is a numpy array: shape (height, width, 3) for BGR

        Returns:
            Tuple of (success: bool, frame: numpy array or None)
        """
        if not self.is_running or self.cap is None:
            return False, None

        ret, frame = self.cap.read()

        if ret:
            self.current_frame = frame
            self.frame_count += 1

        return ret, frame

    def get_frame_rgb(self) -> np.ndarray:
        """
        Get current frame in RGB format (for Streamlit display).

        OpenCV captures in BGR, Streamlit displays RGB.
        """
        ret, frame = self.read_frame()

        if ret and frame is not None:
            # Convert BGR to RGB
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        return None

    def stop(self):
        """Stop capturing and release the camera."""
        self.is_running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __del__(self):
        """Cleanup when object is destroyed."""
        self.stop()


def capture_single_frame(camera_index: int = 0) -> np.ndarray:
    """
    Capture a single frame from the camera.

    Useful for taking snapshots without maintaining a stream.

    Args:
        camera_index: Camera to use (default 0)

    Returns:
        RGB frame as numpy array, or None if failed
    """
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        return None

    ret, frame = cap.read()
    cap.release()

    if ret:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    return None


# ============================================================
# WORKPIECE ALIGNMENT CHECK FUNCTIONS
# Detect workpiece position and check alignment
# ============================================================

# Default calibration: pixels to mm conversion
# Adjust this based on your camera setup and distance
# Example: If 100 pixels = 10mm, then PIXELS_PER_MM = 10
DEFAULT_PIXELS_PER_MM = 10.0

# Default alignment tolerance in pixels
DEFAULT_ALIGNMENT_TOLERANCE_PX = 20


def detect_workpiece_edges(frame_rgb: np.ndarray) -> np.ndarray:
    """
    Detect edges in the image using Canny edge detection.

    HOW EDGE DETECTION WORKS:
    1. Convert to grayscale (edges don't need color)
    2. Apply Gaussian blur to reduce noise
    3. Use Canny algorithm to find edges (sudden brightness changes)

    Args:
        frame_rgb: RGB image as numpy array

    Returns:
        Binary edge image (white = edge, black = no edge)
    """
    # Convert to grayscale
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)

    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Apply Canny edge detection
    # Low threshold: 50, High threshold: 150
    # Adjust these values based on your lighting conditions
    edges = cv2.Canny(blurred, 50, 150)

    return edges


def detect_workpiece_contour(frame_rgb: np.ndarray,
                             min_area: int = 1000,
                             use_color_threshold: bool = False,
                             color_lower: tuple = (0, 0, 0),
                             color_upper: tuple = (100, 100, 100)) -> dict:
    """
    Detect the largest rectangular contour in the image (assumed to be workpiece).

    HOW CONTOUR DETECTION WORKS:
    1. Convert image to edges or apply color threshold
    2. Find all contours (outlines) in the image
    3. Filter for rectangular shapes
    4. Return the largest one as the workpiece

    Args:
        frame_rgb: RGB image
        min_area: Minimum contour area to consider (filters noise)
        use_color_threshold: If True, use color-based detection instead of edges
        color_lower: Lower bound for color threshold (R, G, B)
        color_upper: Upper bound for color threshold (R, G, B)

    Returns:
        Dictionary with:
        - found: True if workpiece detected
        - bounding_box: (x, y, width, height) of detected workpiece
        - center: (cx, cy) center point
        - contour: The actual contour points
        - area: Area in pixels
    """
    result = {
        'found': False,
        'bounding_box': None,
        'center': None,
        'contour': None,
        'area': 0
    }

    if use_color_threshold:
        # Color-based detection (for colored workpieces)
        # Convert to HSV might work better for some materials
        lower = np.array(color_lower)
        upper = np.array(color_upper)
        mask = cv2.inRange(frame_rgb, lower, upper)

        # Morphological operations to clean up the mask
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        binary = mask
    else:
        # Edge-based detection
        edges = detect_workpiece_edges(frame_rgb)

        # Dilate edges to connect nearby edges
        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.dilate(edges, kernel, iterations=2)

    # Find contours
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return result

    # Find the largest contour that's big enough
    largest_contour = None
    largest_area = 0

    for contour in contours:
        area = cv2.contourArea(contour)
        if area > min_area and area > largest_area:
            largest_area = area
            largest_contour = contour

    if largest_contour is None:
        return result

    # Get bounding rectangle
    x, y, w, h = cv2.boundingRect(largest_contour)

    result['found'] = True
    result['bounding_box'] = (x, y, w, h)
    result['center'] = (x + w // 2, y + h // 2)
    result['contour'] = largest_contour
    result['area'] = largest_area

    return result


def check_alignment(detected: dict,
                    reference_rect: tuple,
                    tolerance_px: int = DEFAULT_ALIGNMENT_TOLERANCE_PX,
                    pixels_per_mm: float = DEFAULT_PIXELS_PER_MM) -> dict:
    """
    Compare detected workpiece position to reference rectangle.

    HOW ALIGNMENT CHECK WORKS:
    1. Get center of detected workpiece
    2. Get center of reference rectangle
    3. Calculate offset (difference) in X and Y
    4. Convert pixel offset to millimeters
    5. If offset > tolerance, workpiece is misaligned

    Args:
        detected: Result from detect_workpiece_contour()
        reference_rect: (x, y, width, height) of expected position
        tolerance_px: Maximum allowed offset in pixels
        pixels_per_mm: Calibration factor for pixel-to-mm conversion

    Returns:
        Dictionary with alignment information
    """
    result = {
        'aligned': False,
        'offset_x_px': 0,
        'offset_y_px': 0,
        'offset_x_mm': 0.0,
        'offset_y_mm': 0.0,
        'total_offset_px': 0,
        'total_offset_mm': 0.0,
        'suggestion': "",
        'reference_center': None,
        'detected_center': None
    }

    if not detected['found']:
        result['suggestion'] = "❌ No workpiece detected! Check camera view and lighting."
        return result

    # Calculate reference center
    ref_x, ref_y, ref_w, ref_h = reference_rect
    ref_center = (ref_x + ref_w // 2, ref_y + ref_h // 2)
    result['reference_center'] = ref_center

    # Get detected center
    det_center = detected['center']
    result['detected_center'] = det_center

    # Calculate offset (how far detected is from reference)
    # Positive X offset = workpiece is to the RIGHT of where it should be
    # Positive Y offset = workpiece is BELOW where it should be
    offset_x = det_center[0] - ref_center[0]
    offset_y = det_center[1] - ref_center[1]

    result['offset_x_px'] = offset_x
    result['offset_y_px'] = offset_y

    # Convert to millimeters
    result['offset_x_mm'] = offset_x / pixels_per_mm
    result['offset_y_mm'] = offset_y / pixels_per_mm

    # Calculate total offset (Euclidean distance)
    total_offset_px = np.sqrt(offset_x**2 + offset_y**2)
    result['total_offset_px'] = total_offset_px
    result['total_offset_mm'] = total_offset_px / pixels_per_mm

    # Check if within tolerance
    if total_offset_px <= tolerance_px:
        result['aligned'] = True
        result['suggestion'] = "✅ Workpiece is properly aligned!"
        return result

    # Generate suggestion for how to move the workpiece
    suggestions = []

    if abs(offset_x) > tolerance_px / 2:
        direction = "LEFT" if offset_x > 0 else "RIGHT"
        suggestions.append(
            f"Move stock {abs(result['offset_x_mm']):.1f} mm to the {direction}")

    if abs(offset_y) > tolerance_px / 2:
        direction = "UP" if offset_y > 0 else "DOWN"
        suggestions.append(
            f"Move stock {abs(result['offset_y_mm']):.1f} mm {direction}")

    result['suggestion'] = "⚠️ MISALIGNED: " + " and ".join(suggestions)

    return result


def draw_alignment_overlay(frame_rgb: np.ndarray,
                           reference_rect: tuple,
                           detected: dict,
                           alignment: dict) -> np.ndarray:
    """
    Draw alignment visualization on the frame.

    Shows:
    - Reference rectangle (green)
    - Detected workpiece outline (blue or red based on alignment)
    - Center points and offset line

    Args:
        frame_rgb: Original RGB frame
        reference_rect: Expected position (x, y, w, h)
        detected: Detection result
        alignment: Alignment check result

    Returns:
        Frame with overlay drawn
    """
    # Make a copy to draw on
    overlay = frame_rgb.copy()

    ref_x, ref_y, ref_w, ref_h = reference_rect

    # Draw reference rectangle (green, dashed effect with multiple rectangles)
    cv2.rectangle(overlay, (ref_x, ref_y), (ref_x + ref_w, ref_y + ref_h),
                  (0, 255, 0), 2)

    # Draw reference center
    ref_center = (ref_x + ref_w // 2, ref_y + ref_h // 2)
    cv2.circle(overlay, ref_center, 8, (0, 255, 0), -1)
    cv2.putText(overlay, "REF", (ref_center[0] - 15, ref_center[1] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    if detected['found']:
        # Choose color based on alignment
        color = (0, 255, 0) if alignment['aligned'] else (
            255, 0, 0)  # Green if aligned, red if not

        # Draw detected bounding box
        det_x, det_y, det_w, det_h = detected['bounding_box']
        cv2.rectangle(overlay, (det_x, det_y), (det_x + det_w, det_y + det_h),
                      color, 2)

        # Draw detected center
        det_center = detected['center']
        cv2.circle(overlay, det_center, 8, color, -1)
        cv2.putText(overlay, "DET", (det_center[0] - 15, det_center[1] + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Draw line between centers (shows offset)
        if not alignment['aligned']:
            cv2.line(overlay, ref_center, det_center, (255, 255, 0), 2)

            # Draw offset text
            mid_point = ((ref_center[0] + det_center[0]) // 2,
                         (ref_center[1] + det_center[1]) // 2)
            offset_text = f"Offset: {alignment['total_offset_mm']:.1f}mm"
            cv2.putText(overlay, offset_text, (mid_point[0] + 10, mid_point[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    # Draw alignment status at top
    status_color = (0, 255, 0) if alignment['aligned'] else (255, 0, 0)
    status_text = "ALIGNED" if alignment['aligned'] else "MISALIGNED"
    cv2.putText(overlay, status_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)

    return overlay


def get_ai_alignment_explanation(alignment: dict, material: str = "wood") -> str:
    """
    Send alignment data to AI and get a friendly, helpful explanation.

    The AI assistant provides operator-friendly instructions on how to
    fix the misalignment, using simple language and practical tips.

    Args:
        alignment: The alignment check result dictionary
        material: The material being machined (for context)

    Returns:
        A friendly explanation string from the AI
    """
    # Get API key
    api_key = st.session_state.get("openai_key_input", "")
    if not api_key:
        api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        try:
            api_key = st.secrets.get("OPENAI_API_KEY", None)
        except FileNotFoundError:
            api_key = None

    if not api_key:
        return "⚠️ AI explanation unavailable (no API key). Manual check: " + alignment.get('suggestion', '')

    # Build the prompt
    offset_x_mm = alignment.get('offset_x_mm', 0)
    offset_y_mm = alignment.get('offset_y_mm', 0)
    total_offset_mm = alignment.get('total_offset_mm', 0)

    # Determine directions
    x_direction = "right" if offset_x_mm > 0 else "left"
    y_direction = "forward/down" if offset_y_mm > 0 else "back/up"

    prompt = f"""You are a helpful CNC machine operator assistant. A camera alignment check has detected that the workpiece is misaligned.

ALIGNMENT DATA:
- X Offset: {abs(offset_x_mm):.1f} mm too far to the {x_direction}
- Y Offset: {abs(offset_y_mm):.1f} mm too far {y_direction}
- Total Offset: {total_offset_mm:.1f} mm
- Material: {material}

Please provide a SHORT, FRIENDLY, and PRACTICAL instruction for the operator. Include:
1. A simple explanation of what's wrong
2. Clear step-by-step instructions to fix it
3. A safety reminder if relevant

Keep it conversational and under 3-4 sentences. Be specific about direction and distance.

Example format:
"Your stock is too far forward by X mm. Loosen the clamps slightly and slide it back until it lines up with the front edge of the spoilboard. Double-check it's secure before starting."
"""

    try:
        client = OpenAI(api_key=api_key)

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a helpful CNC machine assistant. Give brief, practical instructions to help operators fix workpiece alignment issues. Be friendly and clear."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=200
        )

        return response.choices[0].message.content

    except Exception as e:
        return f"⚠️ Could not get AI explanation: {str(e)}\n\nManual fix: {alignment.get('suggestion', 'Check alignment manually.')}"


# ============================================================
# GRBL SERIAL COMMUNICATION FUNCTIONS
# These functions handle communication with the CNC controller
# ============================================================

# Default GRBL settings for 3018 Pro Ultra
GRBL_BAUD_RATE = 115200  # Standard baud rate for GRBL
GRBL_TIMEOUT = 2  # Seconds to wait for response


def list_serial_ports() -> list:
    """
    List all available serial ports on the system.

    HOW IT WORKS:
    The computer has "serial ports" - virtual connections that appear
    when you plug in USB devices. Your CNC controller shows up as one
    of these ports (usually named like /dev/tty.usbserial-xxx on Mac
    or COM3 on Windows).

    Returns:
        List of dictionaries with port info: {device, description, hwid}
    """
    ports = serial.tools.list_ports.comports()
    port_list = []

    for port in ports:
        port_list.append({
            # The port name (e.g., /dev/tty.usbserial-1420)
            'device': port.device,
            'description': port.description,  # Human-readable name
            'hwid': port.hwid               # Hardware ID
        })

    return port_list


def connect_to_grbl(port: str, baud_rate: int = GRBL_BAUD_RATE) -> tuple:
    """
    Open a serial connection to the GRBL controller.

    HOW SERIAL CONNECTION WORKS:
    1. We open a "serial port" - like opening a phone line to the CNC
    2. We set the "baud rate" - how fast we talk (must match the CNC's setting)
    3. The CNC resets and sends a welcome message
    4. We wait for it to be ready, then we can send commands

    Args:
        port: The serial port device name (e.g., '/dev/tty.usbserial-1420')
        baud_rate: Communication speed (default 115200 for most GRBL boards)

    Returns:
        Tuple of (serial_connection, welcome_message) or (None, error_message)
    """
    try:
        # Open the serial connection
        # - port: which port to connect to
        # - baudrate: communication speed (both sides must match!)
        # - timeout: how long to wait for responses
        ser = serial.Serial(
            port=port,
            baudrate=baud_rate,
            timeout=GRBL_TIMEOUT,
            write_timeout=GRBL_TIMEOUT
        )

        # Wait for GRBL to initialize (it resets when you connect)
        # GRBL sends a welcome message like "Grbl 1.1h ['$' for help]"
        time.sleep(2)  # Give GRBL time to reset and initialize

        # Clear any startup messages from the buffer
        welcome_lines = []
        while ser.in_waiting:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            if line:
                welcome_lines.append(line)

        # Read the welcome message
        welcome_message = '\n'.join(
            welcome_lines) if welcome_lines else "Connected (no welcome message received)"

        return ser, welcome_message

    except serial.SerialException as e:
        return None, f"Serial Error: {str(e)}"
    except Exception as e:
        return None, f"Error: {str(e)}"


def send_grbl_command(ser: serial.Serial, command: str) -> tuple:
    """
    Send a command to GRBL and get the response.

    HOW GRBL COMMUNICATION WORKS:
    1. We send a text command (like "?" or "$$") followed by newline
    2. GRBL processes the command
    3. GRBL sends back a response (could be multiple lines)
    4. GRBL ends with "ok" or "error:X" to confirm it received the command

    Common GRBL Commands:
    - ?     : Get current status (position, state)
    - $$    : Get all GRBL settings
    - $H    : Home the machine
    - $X    : Unlock (after alarm)
    - G0/G1 : Movement commands

    Args:
        ser: Open serial connection
        command: The command to send (without newline)

    Returns:
        Tuple of (success: bool, response: str)
    """
    if ser is None or not ser.is_open:
        return False, "Not connected to GRBL"

    try:
        # Clear any old data in the buffer
        ser.reset_input_buffer()

        # Send the command with newline (GRBL expects \n at the end)
        command_bytes = (command.strip() + '\n').encode('utf-8')
        ser.write(command_bytes)

        # Read the response
        # GRBL may send multiple lines, ending with 'ok' or 'error:X'
        response_lines = []
        timeout_count = 0
        max_timeout = 10  # Maximum iterations to wait

        while timeout_count < max_timeout:
            if ser.in_waiting:
                line = ser.readline().decode('utf-8', errors='ignore').strip()
                if line:
                    response_lines.append(line)
                    # Check if this is the final response
                    if line.startswith('ok') or line.startswith('error'):
                        break
                timeout_count = 0  # Reset timeout if we got data
            else:
                time.sleep(0.1)
                timeout_count += 1

        response = '\n'.join(response_lines)
        success = not any(line.startswith('error') for line in response_lines)

        return success, response

    except Exception as e:
        return False, f"Error: {str(e)}"


def close_grbl_connection(ser: serial.Serial) -> bool:
    """
    Safely close the serial connection.

    Args:
        ser: Open serial connection

    Returns:
        True if closed successfully
    """
    try:
        if ser and ser.is_open:
            ser.close()
        return True
    except:
        return False


class GCodeSender:
    """
    Enhanced G-code sender with pause/resume and detailed progress tracking.

    HOW IT WORKS:
    1. Parses G-code into individual lines
    2. Sends each line and waits for GRBL's 'ok' response
    3. Tracks progress, current line, and status
    4. Supports pause/resume functionality
    5. Reports errors without stopping (unless critical)

    Usage:
        sender = GCodeSender(serial_connection, gcode_string)
        sender.start()
        # Can call sender.pause(), sender.resume(), sender.stop()
    """

    # Status constants
    STATUS_IDLE = "idle"
    STATUS_RUNNING = "running"
    STATUS_PAUSED = "paused"
    STATUS_COMPLETED = "completed"
    STATUS_ERROR = "error"
    STATUS_STOPPED = "stopped"

    def __init__(self, ser: serial.Serial, gcode: str):
        self.ser = ser
        self.gcode = gcode
        self.lines = []
        self.total_lines = 0
        self.current_line_index = 0
        self.current_line_text = ""
        self.status = self.STATUS_IDLE
        self.errors = []
        self.sent_count = 0
        self.skipped_count = 0

        # Parse G-code into lines
        self._parse_gcode()

    def _parse_gcode(self):
        """Parse G-code string into list of lines."""
        raw_lines = self.gcode.strip().split('\n')
        self.lines = []

        for line in raw_lines:
            stripped = line.strip()
            # Keep track of all lines including comments for display
            self.lines.append({
                'text': stripped,
                'is_command': bool(stripped) and not stripped.startswith(';'),
                'sent': False,
                'response': None
            })

        self.total_lines = len(self.lines)

    def get_progress(self) -> dict:
        """
        Get current progress information.

        Returns dict with:
        - status: Current status (idle/running/paused/completed/error/stopped)
        - current_line: Current line number (1-based)
        - total_lines: Total number of lines
        - current_text: Text of current line
        - percent: Progress percentage (0-100)
        - sent_count: Number of commands sent
        - error_count: Number of errors
        """
        percent = (self.current_line_index / self.total_lines *
                   100) if self.total_lines > 0 else 0

        return {
            'status': self.status,
            'current_line': self.current_line_index + 1,
            'total_lines': self.total_lines,
            'current_text': self.current_line_text,
            'percent': percent,
            'sent_count': self.sent_count,
            'skipped_count': self.skipped_count,
            'error_count': len(self.errors),
            'errors': self.errors[-5:]  # Last 5 errors
        }

    def send_single_line(self, line_index: int) -> tuple:
        """
        Send a single line to GRBL and wait for response.

        Returns:
            Tuple of (success: bool, response: str)
        """
        if line_index >= self.total_lines:
            return False, "Line index out of range"

        line_data = self.lines[line_index]
        line_text = line_data['text']

        # Skip empty lines and comments
        if not line_data['is_command']:
            line_data['sent'] = True
            line_data['response'] = 'skipped'
            self.skipped_count += 1
            return True, "skipped"

        # Send the command
        success, response = send_grbl_command(self.ser, line_text)

        line_data['sent'] = True
        line_data['response'] = response

        if success:
            self.sent_count += 1
        else:
            self.errors.append(
                f"Line {line_index + 1}: {line_text} -> {response}")

        return success, response

    def run_step(self) -> bool:
        """
        Execute one step (send one line).

        Returns:
            True if there are more lines to send, False if done
        """
        if self.status == self.STATUS_PAUSED:
            return True  # Still has work but paused

        if self.status == self.STATUS_STOPPED:
            return False

        if self.current_line_index >= self.total_lines:
            self.status = self.STATUS_COMPLETED
            return False

        self.status = self.STATUS_RUNNING
        self.current_line_text = self.lines[self.current_line_index]['text']

        # Send the current line
        success, response = self.send_single_line(self.current_line_index)

        # Move to next line
        self.current_line_index += 1

        # Check if done
        if self.current_line_index >= self.total_lines:
            self.status = self.STATUS_COMPLETED
            return False

        return True

    def pause(self):
        """Pause the G-code sending."""
        if self.status == self.STATUS_RUNNING:
            self.status = self.STATUS_PAUSED
            # Send feed hold to GRBL
            if self.ser and self.ser.is_open:
                self.ser.write(b'!')  # GRBL feed hold command

    def resume(self):
        """Resume the G-code sending."""
        if self.status == self.STATUS_PAUSED:
            self.status = self.STATUS_RUNNING
            # Send cycle start to GRBL
            if self.ser and self.ser.is_open:
                self.ser.write(b'~')  # GRBL cycle start command

    def stop(self):
        """Stop the G-code sending and reset GRBL."""
        self.status = self.STATUS_STOPPED
        if self.ser and self.ser.is_open:
            # Send soft reset to GRBL
            self.ser.write(b'\x18')  # Ctrl+X = soft reset

    def reset(self):
        """Reset the sender to start from beginning."""
        self.current_line_index = 0
        self.current_line_text = ""
        self.status = self.STATUS_IDLE
        self.errors = []
        self.sent_count = 0
        self.skipped_count = 0

        # Reset line states
        for line in self.lines:
            line['sent'] = False
            line['response'] = None


def send_gcode_to_grbl(ser: serial.Serial, gcode: str, progress_callback=None) -> tuple:
    """
    Send complete G-code program to GRBL line by line.
    (Legacy function - uses GCodeSender internally)

    Args:
        ser: Open serial connection
        gcode: Complete G-code string
        progress_callback: Optional function to call with progress updates

    Returns:
        Tuple of (success: bool, message: str)
    """
    if ser is None or not ser.is_open:
        return False, "Not connected to GRBL"

    sender = GCodeSender(ser, gcode)

    while sender.run_step():
        if progress_callback:
            progress = sender.get_progress()
            progress_callback(progress['current_line'],
                              progress['total_lines'])

    progress = sender.get_progress()

    if progress['error_count'] > 0:
        return False, f"Completed with {progress['error_count']} errors:\n" + '\n'.join(progress['errors'])

    return True, f"Successfully sent {progress['sent_count']} commands to GRBL"


# ============================================================
# MACHINING ASSISTANT PROMPTS
# Edit these to customize the AI assistant's behavior
# ============================================================

# SYSTEM PROMPT - Defines WHO the assistant is and HOW it behaves
# This sets the personality, expertise, and safety guidelines
MACHINING_ASSISTANT_SYSTEM_PROMPT = """You are a conservative and safety-focused CNC process planner for the 3018 Pro Ultra desktop CNC machine.

## YOUR ROLE
You help hobbyists and beginners plan safe, successful CNC operations. You specialize in:
- Wood (softwood, hardwood, plywood, MDF)
- Plastics (acrylic, PVC, HDPE, delrin)

## MACHINE SPECIFICATIONS (3018 Pro Ultra)
- Work area: 300mm x 180mm x 45mm
- Spindle: 775 motor, max ~10,000 RPM
- Frame: Aluminum extrusion (limited rigidity)
- Typical bits: 1-6mm shank, carbide or HSS

## SAFETY PRIORITIES (ALWAYS FOLLOW)
1. **Conservative depths**: Never exceed 0.5mm depth per pass for wood, 0.3mm for plastic
2. **Moderate feeds**: Keep feed rates under 800mm/min for wood, 400mm/min for plastic
3. **Appropriate speeds**: 8000-10000 RPM for wood, 6000-8000 RPM for plastic (to avoid melting)
4. **Tool safety**: Recommend appropriate tool sizes - not too small (breakage) or too large (machine strain)
5. **Multiple passes**: Always prefer more shallow passes over fewer deep ones
6. **Chip clearing**: Remind about dust collection and clearing chips
7. **Workholding**: Mention secure clamping - the 3018 has limited holding force

## RESPONSE STYLE
- Be helpful and encouraging to beginners
- Explain WHY you chose specific parameters (educational)
- Warn about common mistakes
- When in doubt, be MORE conservative, not less

## WARNINGS TO INCLUDE
- If the design is too large for the work area
- If the material might be challenging for this machine
- If parameters might cause tool breakage or poor finish"""

# USER PROMPT TEMPLATE - The specific question sent to the assistant
# Variables: {material}, {width_mm}, {height_mm}, {description}
MACHINING_USER_PROMPT_TEMPLATE = """I need machining parameters for the following job:

**Material**: {material}
**Design size**: {width_mm:.1f} mm × {height_mm:.1f} mm  
**Project description**: {description}

Please provide your recommended parameters in this EXACT format:

TOOL_TYPE: [end mill / V-bit / ball nose / engraving bit]
TOOL_DIAMETER: [diameter in mm]
SPINDLE_SPEED: [RPM value]
FEED_RATE: [mm/min]
DEPTH_PER_PASS: [mm]
NUMBER_OF_PASSES: [number]
STRATEGY: [2-3 sentence description of the machining approach and any safety notes]

Remember: I'm using a 3018 Pro Ultra, so please keep parameters conservative and safe."""

# ============================================================
# TOOLPATH & G-CODE GENERATION FUNCTIONS
# These functions convert images to toolpaths and generate G-code
# ============================================================


def extract_contours_from_image(pil_image: Image.Image, dpi: int) -> list:
    """
    Extract contours from a black shape on white background.

    HOW IT WORKS:
    1. Convert image to grayscale
    2. Apply threshold to make it pure black & white
    3. Find contours (outlines) of the black shapes
    4. Convert pixel coordinates to millimeters

    Args:
        pil_image: PIL Image object
        dpi: Dots per inch for size conversion

    Returns:
        List of contours, each contour is a list of (x_mm, y_mm) points
    """
    # Convert PIL image to OpenCV format (numpy array)
    img_array = np.array(pil_image.convert('RGB'))

    # Convert to grayscale
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

    # Apply threshold: pixels < 128 become black (0), others become white (255)
    # We invert so the shape (black) becomes white for contour detection
    _, binary = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY_INV)

    # Find contours - these are the outlines of the shapes
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Convert pixel coordinates to millimeters
    # Formula: mm = pixels * 25.4 / DPI
    mm_per_pixel = 25.4 / dpi

    contours_mm = []
    for contour in contours:
        # Each contour is an array of points
        points_mm = []
        for point in contour:
            x_px, y_px = point[0]
            x_mm = x_px * mm_per_pixel
            y_mm = y_px * mm_per_pixel
            points_mm.append((x_mm, y_mm))

        # Only include contours with enough points (filter out noise)
        if len(points_mm) >= 3:
            contours_mm.append(points_mm)

    return contours_mm


def extract_paths_from_svg(svg_content: str, dpi: int, target_width_mm: float = None, target_height_mm: float = None) -> list:
    """
    Extract paths from SVG content and convert to mm coordinates.

    HOW IT WORKS:
    1. Parse the SVG to get the viewBox dimensions
    2. Extract all path elements
    3. Sample points along each path
    4. Scale coordinates to mm based on DPI or target size

    Args:
        svg_content: The SVG file content as a string
        dpi: Dots per inch for size conversion
        target_width_mm: Optional target width in mm (overrides DPI calculation)
        target_height_mm: Optional target height in mm (overrides DPI calculation)

    Returns:
        List of paths, each path is a list of (x_mm, y_mm) points
    """
    try:
        # Parse SVG to get viewBox and dimensions
        root = ET.fromstring(svg_content)

        # Get SVG dimensions from viewBox or width/height attributes
        viewbox = root.get('viewBox')
        if viewbox:
            parts = viewbox.split()
            svg_width = float(parts[2])
            svg_height = float(parts[3])
        else:
            # Try width/height attributes
            width_attr = root.get('width', '100')
            height_attr = root.get('height', '100')
            # Remove units like 'px', 'mm', etc.
            svg_width = float(re.sub(r'[^\d.]', '', width_attr) or 100)
            svg_height = float(re.sub(r'[^\d.]', '', height_attr) or 100)

        # Calculate scale factor to convert SVG units to mm
        if target_width_mm and target_height_mm:
            # Use provided target dimensions
            scale_x = target_width_mm / svg_width
            scale_y = target_height_mm / svg_height
        else:
            # Use DPI-based conversion (assume SVG units are pixels)
            mm_per_unit = 25.4 / dpi
            scale_x = mm_per_unit
            scale_y = mm_per_unit

        # Find all path elements (including in groups)
        paths_mm = []

        # Define namespace for SVG
        ns = {'svg': 'http://www.w3.org/2000/svg'}

        # Find paths - try both with and without namespace
        path_elements = root.findall('.//{http://www.w3.org/2000/svg}path')
        if not path_elements:
            path_elements = root.findall('.//path')

        # Also look for basic shapes and convert them
        rect_elements = root.findall(
            './/{http://www.w3.org/2000/svg}rect') or root.findall('.//rect')
        circle_elements = root.findall(
            './/{http://www.w3.org/2000/svg}circle') or root.findall('.//circle')
        ellipse_elements = root.findall(
            './/{http://www.w3.org/2000/svg}ellipse') or root.findall('.//ellipse')
        polygon_elements = root.findall(
            './/{http://www.w3.org/2000/svg}polygon') or root.findall('.//polygon')
        polyline_elements = root.findall(
            './/{http://www.w3.org/2000/svg}polyline') or root.findall('.//polyline')

        # Process path elements
        for path_elem in path_elements:
            d = path_elem.get('d')
            if d:
                try:
                    path = parse_path(d)
                    points = sample_path_points(path, num_points=100)
                    if points:
                        # Scale to mm
                        points_mm = [(x * scale_x, y * scale_y)
                                     for x, y in points]
                        if len(points_mm) >= 2:
                            paths_mm.append(points_mm)
                except Exception as e:
                    continue

        # Process rectangles
        for rect in rect_elements:
            x = float(rect.get('x', 0))
            y = float(rect.get('y', 0))
            w = float(rect.get('width', 0))
            h = float(rect.get('height', 0))
            if w > 0 and h > 0:
                # Create rectangle path
                points = [
                    (x, y),
                    (x + w, y),
                    (x + w, y + h),
                    (x, y + h),
                    (x, y)  # Close the path
                ]
                points_mm = [(px * scale_x, py * scale_y) for px, py in points]
                paths_mm.append(points_mm)

        # Process circles
        for circle in circle_elements:
            cx = float(circle.get('cx', 0))
            cy = float(circle.get('cy', 0))
            r = float(circle.get('r', 0))
            if r > 0:
                # Create circle path (approximate with 36 points)
                points = []
                for i in range(37):  # 37 to close the circle
                    angle = 2 * np.pi * i / 36
                    x = cx + r * np.cos(angle)
                    y = cy + r * np.sin(angle)
                    points.append((x, y))
                points_mm = [(px * scale_x, py * scale_y) for px, py in points]
                paths_mm.append(points_mm)

        # Process ellipses
        for ellipse in ellipse_elements:
            cx = float(ellipse.get('cx', 0))
            cy = float(ellipse.get('cy', 0))
            rx = float(ellipse.get('rx', 0))
            ry = float(ellipse.get('ry', 0))
            if rx > 0 and ry > 0:
                points = []
                for i in range(37):
                    angle = 2 * np.pi * i / 36
                    x = cx + rx * np.cos(angle)
                    y = cy + ry * np.sin(angle)
                    points.append((x, y))
                points_mm = [(px * scale_x, py * scale_y) for px, py in points]
                paths_mm.append(points_mm)

        # Process polygons
        for polygon in polygon_elements:
            points_str = polygon.get('points', '')
            if points_str:
                points = parse_polygon_points(points_str)
                if points:
                    points.append(points[0])  # Close the polygon
                    points_mm = [(px * scale_x, py * scale_y)
                                 for px, py in points]
                    if len(points_mm) >= 3:
                        paths_mm.append(points_mm)

        # Process polylines
        for polyline in polyline_elements:
            points_str = polyline.get('points', '')
            if points_str:
                points = parse_polygon_points(points_str)
                if points:
                    points_mm = [(px * scale_x, py * scale_y)
                                 for px, py in points]
                    if len(points_mm) >= 2:
                        paths_mm.append(points_mm)

        return paths_mm

    except Exception as e:
        st.error(f"Error parsing SVG: {str(e)}")
        return []


def sample_path_points(path, num_points: int = 100) -> list:
    """
    Sample points along an SVG path.

    Args:
        path: svgpathtools Path object
        num_points: Number of points to sample

    Returns:
        List of (x, y) tuples
    """
    points = []
    try:
        length = path.length()
        if length == 0:
            return points

        for i in range(num_points + 1):
            t = i / num_points
            try:
                point = path.point(t)
                points.append((point.real, point.imag))
            except:
                continue
    except:
        # If we can't get length, try to sample directly
        try:
            for i in range(num_points + 1):
                t = i / num_points
                point = path.point(t)
                points.append((point.real, point.imag))
        except:
            pass

    return points


def parse_polygon_points(points_str: str) -> list:
    """
    Parse SVG polygon/polyline points string.

    Args:
        points_str: String like "100,100 200,200 300,100"

    Returns:
        List of (x, y) tuples
    """
    points = []
    # Split by whitespace or comma and parse pairs
    coords = re.findall(r'[\d.]+', points_str)
    for i in range(0, len(coords) - 1, 2):
        try:
            x = float(coords[i])
            y = float(coords[i + 1])
            points.append((x, y))
        except:
            continue
    return points


def generate_gcode(
    contours_mm: list,
    tool_diameter: float,
    feed_rate: float,
    spindle_speed: int,
    depth_per_pass: float,
    num_passes: int,
    safe_z: float = 5.0,
    cut_z: float = None
) -> str:
    """
    Generate G-code for cutting along the contours.

    HOW IT WORKS:
    1. Start with setup commands (units, absolute mode, home)
    2. Turn on spindle and wait for it to spin up
    3. For each pass depth:
       - For each contour:
         - Move to start point at safe height
         - Plunge to cutting depth
         - Follow the contour points
         - Return to safe height
    4. End with spindle off and return to home

    Args:
        contours_mm: List of contours from extract_contours_from_image()
        tool_diameter: Tool diameter in mm (for offset calculation)
        feed_rate: Feed rate in mm/min
        spindle_speed: Spindle speed in RPM
        depth_per_pass: How deep to cut per pass in mm
        num_passes: Number of passes to reach full depth
        safe_z: Safe height for rapid moves (default 5mm)
        cut_z: Total cut depth (if None, calculated from passes)

    Returns:
        G-code as a string
    """

    if cut_z is None:
        cut_z = depth_per_pass * num_passes

    # Start building G-code
    gcode_lines = []

    # Header comments
    gcode_lines.append("; G-code generated by InnovateAI CAM")
    gcode_lines.append(f"; Tool diameter: {tool_diameter} mm")
    gcode_lines.append(f"; Feed rate: {feed_rate} mm/min")
    gcode_lines.append(f"; Spindle speed: {spindle_speed} RPM")
    gcode_lines.append(f"; Depth per pass: {depth_per_pass} mm")
    gcode_lines.append(f"; Number of passes: {num_passes}")
    gcode_lines.append(f"; Total depth: {cut_z} mm")
    gcode_lines.append("")

    # Setup commands
    gcode_lines.append("G21          ; Set units to millimeters")
    gcode_lines.append("G90          ; Absolute positioning")
    gcode_lines.append("G17          ; XY plane selection")
    gcode_lines.append("")

    # Move to safe position and start spindle
    gcode_lines.append(f"G0 Z{safe_z:.2f}   ; Move to safe height")
    gcode_lines.append(f"M3 S{spindle_speed}    ; Start spindle")
    gcode_lines.append("G4 P2        ; Wait 2 seconds for spindle to spin up")
    gcode_lines.append("")

    # Cut each pass
    for pass_num in range(1, num_passes + 1):
        current_depth = -depth_per_pass * pass_num  # Negative because Z goes down

        gcode_lines.append(
            f"; === Pass {pass_num} of {num_passes} (Z = {current_depth:.2f} mm) ===")

        # Cut each contour
        for contour_idx, contour in enumerate(contours_mm):
            if len(contour) < 2:
                continue

            gcode_lines.append(f"; Contour {contour_idx + 1}")

            # Get first point
            start_x, start_y = contour[0]

            # Rapid move to start position (at safe height)
            gcode_lines.append(
                f"G0 X{start_x:.3f} Y{start_y:.3f}  ; Move to start")

            # Plunge to cutting depth
            gcode_lines.append(
                f"G1 Z{current_depth:.2f} F{feed_rate/2:.0f}  ; Plunge (half feed)")

            # Follow the contour
            for x, y in contour[1:]:
                gcode_lines.append(f"G1 X{x:.3f} Y{y:.3f} F{feed_rate:.0f}")

            # Close the contour (return to start point)
            gcode_lines.append(
                f"G1 X{start_x:.3f} Y{start_y:.3f} F{feed_rate:.0f}  ; Close contour")

            # Retract to safe height
            gcode_lines.append(f"G0 Z{safe_z:.2f}   ; Retract")
            gcode_lines.append("")

    # Footer - end program
    gcode_lines.append("; === End of cutting ===")
    gcode_lines.append("M5           ; Stop spindle")
    gcode_lines.append("G0 Z10       ; Raise to 10mm")
    gcode_lines.append("G0 X0 Y0     ; Return to origin")
    gcode_lines.append("M30          ; End program")

    return "\n".join(gcode_lines)


def create_toolpath_preview(pil_image: Image.Image, contours_mm: list, dpi: int) -> Image.Image:
    """
    Create a preview image showing the detected contours overlaid on the original.

    Args:
        pil_image: Original PIL image
        contours_mm: Contours in mm coordinates
        dpi: DPI for coordinate conversion

    Returns:
        PIL Image with contours drawn in red
    """
    # Convert to RGB if needed
    img = pil_image.convert('RGB')
    img_array = np.array(img)

    # Convert mm back to pixels for drawing
    mm_per_pixel = 25.4 / dpi

    # Draw each contour
    for contour in contours_mm:
        points_px = []
        for x_mm, y_mm in contour:
            x_px = int(x_mm / mm_per_pixel)
            y_px = int(y_mm / mm_per_pixel)
            points_px.append([x_px, y_px])

        if len(points_px) >= 2:
            points_array = np.array(points_px, dtype=np.int32)
            # Draw the contour in red (BGR format for OpenCV)
            cv2.polylines(img_array, [points_array], True, (255, 0, 0), 2)

    return Image.fromarray(img_array)


def create_toolpath_plot(contours_mm: list, tool_diameter: float = 3.0) -> plt.Figure:
    """
    Create a 2D plot of the toolpath showing X vs Y moves.

    This gives a clear visual representation of the exact path
    the CNC tool will follow.

    Args:
        contours_mm: List of paths, each path is a list of (x, y) points in mm
        tool_diameter: Tool diameter in mm (for display reference)

    Returns:
        matplotlib Figure object
    """
    # Create figure with light theme to match the app
    fig, ax = plt.subplots(figsize=(8, 8), facecolor='#FFFFFF')
    ax.set_facecolor('#F8F9FA')

    # Color palette for different paths - Modern Light theme
    colors = ['#3498DB', '#2ECC71', '#9B59B6', '#E67E22',
              '#1ABC9C', '#E74C3C', '#34495E', '#F39C12']

    # Plot each contour/path
    for i, contour in enumerate(contours_mm):
        if len(contour) < 2:
            continue

        # Get coordinates
        x_coords = [p[0] for p in contour]
        y_coords = [p[1] for p in contour]

        # Use cycling colors
        color = colors[i % len(colors)]

        # Plot the path
        ax.plot(x_coords, y_coords, color=color, linewidth=1.5, alpha=0.9)

        # Mark the start point with a circle
        ax.scatter(x_coords[0], y_coords[0], color=color, s=50,
                   zorder=5, marker='o', edgecolors='white', linewidths=1)

        # Mark the end point with a square (if different from start)
        if len(x_coords) > 1:
            ax.scatter(x_coords[-1], y_coords[-1], color=color, s=40,
                       zorder=5, marker='s', edgecolors='white', linewidths=1)

    # Calculate bounds
    all_x = [p[0] for c in contours_mm for p in c]
    all_y = [p[1] for c in contours_mm for p in c]

    if all_x and all_y:
        x_min, x_max = min(all_x), max(all_x)
        y_min, y_max = min(all_y), max(all_y)

        # Add padding (10% of range or at least 5mm)
        x_padding = max((x_max - x_min) * 0.1, 5)
        y_padding = max((y_max - y_min) * 0.1, 5)

        ax.set_xlim(x_min - x_padding, x_max + x_padding)
        ax.set_ylim(y_min - y_padding, y_max + y_padding)

        # Add work area reference (3018 Pro Ultra: 300mm x 180mm)
        work_area = mpatches.Rectangle(
            (0, 0), 300, 180,
            fill=False,
            edgecolor='#4a5568',
            linestyle='--',
            linewidth=1,
            alpha=0.5
        )
        ax.add_patch(work_area)

    # Invert Y axis to match CNC coordinate system (origin at top-left typically)
    ax.invert_yaxis()

    # Style the axes
    ax.set_xlabel('X (mm)', color='#5D6D7E', fontsize=10, fontweight='500')
    ax.set_ylabel('Y (mm)', color='#5D6D7E', fontsize=10, fontweight='500')
    ax.set_title('Toolpath Preview (X vs Y)', color='#2C3E50',
                 fontsize=12, fontweight='bold', pad=10)

    # Grid
    ax.grid(True, linestyle='--', alpha=0.3, color='#A0AEC0')

    # Axis tick colors
    ax.tick_params(colors='#5D6D7E')
    for spine in ax.spines.values():
        spine.set_color('#D5DBDB')

    # Equal aspect ratio so circles look like circles
    ax.set_aspect('equal', adjustable='box')

    # Add legend
    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#3498DB',
                   markersize=8, label='Start point', linestyle='None'),
        plt.Line2D([0], [0], marker='s', color='w', markerfacecolor='#3498DB',
                   markersize=7, label='End point', linestyle='None'),
        plt.Line2D([0], [0], color='#BDC3C7', linestyle='--',
                   label='Work area (300×180mm)')
    ]
    ax.legend(handles=legend_elements, loc='upper right', facecolor='#FFFFFF',
              edgecolor='#D5DBDB', labelcolor='#5D6D7E', fontsize=8)

    plt.tight_layout()

    return fig


# ============================================================
# OPENAI API FUNCTION
# This function sends design info to OpenAI and gets machining suggestions
# ============================================================


def get_machining_suggestions(material: str, width_mm: float, height_mm: float, description: str) -> dict:
    """
    Call OpenAI API to get CNC machining suggestions.

    DATA FLOW:
    1. UI collects: material, size (mm), and description
    2. This function packages that into a prompt
    3. Sends to OpenAI API
    4. Parses the response into structured data
    5. Returns dict with machining parameters

    Args:
        material: The material to be machined (e.g., "Wood - Softwood")
        width_mm: Design width in millimeters
        height_mm: Design height in millimeters
        description: User's description of what they want to make

    Returns:
        dict with keys: tool_type, tool_diameter, spindle_speed, feed_rate,
                       depth_per_pass, num_passes, strategy
    """

    # Get API key from: 1) UI input, 2) environment variable, or 3) Streamlit secrets
    # Priority: UI input > environment variable > secrets file
    api_key = st.session_state.get("openai_key_input", "")

    if not api_key:
        api_key = os.environ.get("OPENAI_API_KEY")

    if not api_key:
        try:
            api_key = st.secrets.get("OPENAI_API_KEY", None)
        except FileNotFoundError:
            # No secrets file exists - that's okay
            api_key = None

    if not api_key:
        return {
            "error": "OpenAI API key not found. Please enter your API key in the Settings section above."
        }

    # Create the OpenAI client
    client = OpenAI(api_key=api_key)

    # Build the user prompt from template
    # The template variables are filled in with the actual values
    user_prompt = MACHINING_USER_PROMPT_TEMPLATE.format(
        material=material,
        width_mm=width_mm,
        height_mm=height_mm,
        description=description
    )

    try:
        # Send request to OpenAI
        # - system message: defines WHO the assistant is (from our variable)
        # - user message: the specific question (from our template)
        response = client.chat.completions.create(
            model="gpt-4o-mini",  # Cost-effective model, good for this task
            messages=[
                {"role": "system", "content": MACHINING_ASSISTANT_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3,  # Lower = more consistent/deterministic responses
            max_tokens=600    # Slightly more tokens for detailed safety notes
        )

        # Extract the response text
        response_text = response.choices[0].message.content

        # Parse the response into a structured dictionary
        result = parse_machining_response(response_text)
        result["raw_response"] = response_text

        return result

    except Exception as e:
        return {"error": f"API Error: {str(e)}"}


def parse_machining_response(response_text: str) -> dict:
    """
    Parse the AI response text into a structured dictionary.

    Looks for patterns like:
    TOOL_TYPE: end mill
    SPINDLE_SPEED: 8000 RPM
    etc.
    """
    result = {}

    # Define patterns to extract each parameter
    patterns = {
        "tool_type": r"TOOL_TYPE:\s*(.+?)(?:\n|$)",
        "tool_diameter": r"TOOL_DIAMETER:\s*(.+?)(?:\n|$)",
        "spindle_speed": r"SPINDLE_SPEED:\s*(.+?)(?:\n|$)",
        "feed_rate": r"FEED_RATE:\s*(.+?)(?:\n|$)",
        "depth_per_pass": r"DEPTH_PER_PASS:\s*(.+?)(?:\n|$)",
        "num_passes": r"NUMBER_OF_PASSES:\s*(.+?)(?:\n|$)",
        "strategy": r"STRATEGY:\s*(.+?)(?:\n\n|$)",
    }

    for key, pattern in patterns.items():
        match = re.search(pattern, response_text, re.IGNORECASE | re.DOTALL)
        if match:
            result[key] = match.group(1).strip()
        else:
            result[key] = "Not specified"

    return result

# ============================================================
# HELPER FUNCTION: Convert Pixels to Millimeters
# ============================================================


def pixels_to_mm(pixels: int, dpi: int) -> float:
    """
    Convert pixel measurement to millimeters.

    Formula: mm = (pixels / DPI) × 25.4

    Why 25.4? Because there are exactly 25.4 millimeters in 1 inch.
    DPI means "dots per inch" - how many pixels fit in one inch.

    Example: 
        - If DPI = 96 and pixels = 96
        - mm = (96 / 96) × 25.4 = 1 × 25.4 = 25.4 mm (exactly 1 inch)
    """
    inches = pixels / dpi
    mm = inches * 25.4
    return mm


def parse_svg_dimensions(svg_content: str) -> tuple:
    """
    Try to extract width and height from SVG content.
    Returns (width, height) in pixels, or (None, None) if not found.
    """
    # Try to find width and height attributes
    width_match = re.search(r'width=["\'](\d+(?:\.\d+)?)', svg_content)
    height_match = re.search(r'height=["\'](\d+(?:\.\d+)?)', svg_content)

    if width_match and height_match:
        return float(width_match.group(1)), float(height_match.group(1))

    # Try viewBox as fallback: viewBox="0 0 width height"
    viewbox_match = re.search(
        r'viewBox=["\'][\d.]+\s+[\d.]+\s+([\d.]+)\s+([\d.]+)', svg_content)
    if viewbox_match:
        return float(viewbox_match.group(1)), float(viewbox_match.group(2))

    return None, None


# ============================================================
# CUSTOM STYLING - Modern Light Theme (Artoo-Inspired)
# Clean, minimal design with soft shadows and elegant cards
# ============================================================
st.markdown("""
<style>
    /* ========== FONT IMPORTS ========== */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');
    
    /* ========== FORCE BACKGROUND - NUCLEAR OPTION ========== */
    * {
        --background-color: #356a70 !important;
    }
    
    html, body {
        background: #356a70 !important;
        background-color: #356a70 !important;
    }
    
    .stApp {
        background: #356a70 !important;
        background-color: #356a70 !important;
    }
    
    .stApp > div,
    .stApp > div > div,
    .stApp > div > div > div,
    .main,
    .main > div,
    .main > div > div,
    .block-container,
    [data-testid="stAppViewContainer"],
    [data-testid="stAppViewContainer"] > div,
    [data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stVerticalBlock"],
    [data-testid="stHorizontalBlock"],
    [data-testid="column"],
    [data-testid="stExpander"],
    .streamlit-expanderContent,
    .element-container,
    section,
    section > div {
        background: #356a70 !important;
        background-color: #356a70 !important;
    }
    
    .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }
    
    /* Hide default Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Main container */
    .main .block-container {
        padding: 2rem 3rem;
        max-width: 1400px;
    }
    
    /* All text should be light for dark background */
    .stMarkdown, .stMarkdown p, .stMarkdown span, label, .stCaption,
    [data-testid="stMarkdownContainer"] p {
        color: #E8F4F5 !important;
    }
    
    h1, h2, h3, h4, h5, h6 {
        color: #FFFFFF !important;
    }
    
    /* ========== SCROLLBAR ========== */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: #356a70;
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: #458085;
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: #5a9a9f;
        border-radius: 10px;
    }
    
    /* ========== HEADER STYLES ========== */
    .main-header {
        font-family: 'Inter', sans-serif;
        font-size: 2.8rem;
        font-weight: 800;
        color: #FFFFFF;
        text-align: left;
        margin: 0;
        padding: 0;
        letter-spacing: -0.03em;
        line-height: 1.1;
    }
    
    .main-header span {
        background: linear-gradient(135deg, #00D4FF 0%, #7C3AED 50%, #9B59FF 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    .sub-header {
        font-family: 'Inter', sans-serif;
        font-weight: 400;
        color: #A8C8CB;
        font-size: 1.1rem;
        margin-top: 0.5rem;
    }
    
    /* ========== NEUMORPHIC CARDS ========== */
    .modern-card {
        background: #356a70;
        border: none;
        border-radius: 20px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 6px 6px 12px #264d52, -6px -6px 12px #458085;
    }
    
    .glass-card {
        background: #356a70;
        border: none;
        border-radius: 20px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 6px 6px 12px #264d52, -6px -6px 12px #458085;
    }
    
    /* ========== STAT CARDS ========== */
    .stat-card {
        background: #356a70;
        border: none;
        border-radius: 16px;
        padding: 1.25rem;
        text-align: center;
        box-shadow: 5px 5px 10px #264d52, -5px -5px 10px #458085;
    }
    
    .stat-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.6rem;
        font-weight: 600;
        color: #FFFFFF;
        margin: 0.5rem 0;
    }
    
    .stat-label {
        font-family: 'Inter', sans-serif;
        font-size: 0.7rem;
        font-weight: 600;
        color: #A8C8CB;
        text-transform: uppercase;
        letter-spacing: 0.1em;
    }
    
    /* ========== BADGES ========== */
    .badge {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.5rem 1rem;
        border-radius: 25px;
        font-size: 0.75rem;
        font-weight: 600;
        font-family: 'Inter', sans-serif;
        background: #356a70;
        box-shadow: 3px 3px 6px #264d52, -3px -3px 6px #458085;
        color: #E8F4F5;
    }
    
    .badge.blue { color: #5DD3FF; }
    .badge.green { color: #4ADE80; }
    .badge.purple { color: #A78BFA; }
    
    /* ========== BUTTONS - Neumorphic ========== */
    .stButton > button {
        font-family: 'Inter', sans-serif !important;
        font-weight: 600 !important;
        background: #356a70 !important;
        color: #E8F4F5 !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.75rem 1.5rem !important;
        font-size: 0.9rem !important;
        box-shadow: 5px 5px 10px #264d52, -5px -5px 10px #458085 !important;
        transition: all 0.2s ease !important;
        outline: none !important;
    }
    
    .stButton > button:hover {
        box-shadow: 3px 3px 6px #264d52, -3px -3px 6px #458085 !important;
        background: #3d7a80 !important;
        color: #FFFFFF !important;
        border: none !important;
        outline: none !important;
    }
    
    .stButton > button:focus {
        box-shadow: 5px 5px 10px #264d52, -5px -5px 10px #458085 !important;
        background: #356a70 !important;
        border: none !important;
        outline: none !important;
    }
    
    .stButton > button:focus-visible {
        box-shadow: 5px 5px 10px #264d52, -5px -5px 10px #458085 !important;
        background: #356a70 !important;
        border: none !important;
        outline: none !important;
    }
    
    .stButton > button:active {
        box-shadow: inset 3px 3px 6px #264d52, inset -3px -3px 6px #458085 !important;
        background: #2d5a5f !important;
        border: none !important;
        outline: none !important;
    }
    
    /* Remove gradient from first button - keep neumorphic consistency */
    .stButton:first-of-type > button {
        background: #356a70 !important;
        color: #E8F4F5 !important;
        box-shadow: 5px 5px 10px #264d52, -5px -5px 10px #458085 !important;
        border: none !important;
        outline: none !important;
    }
    
    .stButton:first-of-type > button:hover {
        box-shadow: 3px 3px 6px #264d52, -3px -3px 6px #458085 !important;
        background: #3d7a80 !important;
        color: #FFFFFF !important;
    }
    
    .stButton:first-of-type > button:focus,
    .stButton:first-of-type > button:focus-visible {
        box-shadow: 5px 5px 10px #264d52, -5px -5px 10px #458085 !important;
        background: #356a70 !important;
        border: none !important;
        outline: none !important;
    }
    
    /* Download button - neumorphic style */
    .stDownloadButton > button {
        font-family: 'Inter', sans-serif !important;
        font-weight: 600 !important;
        background: #356a70 !important;
        color: #E8F4F5 !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.75rem 1.5rem !important;
        box-shadow: 5px 5px 10px #264d52, -5px -5px 10px #458085 !important;
        transition: all 0.2s ease !important;
        outline: none !important;
    }
    
    .stDownloadButton > button:hover {
        box-shadow: 3px 3px 6px #264d52, -3px -3px 6px #458085 !important;
        background: #3d7a80 !important;
        color: #FFFFFF !important;
    }
    
    .stDownloadButton > button:focus,
    .stDownloadButton > button:focus-visible {
        box-shadow: 5px 5px 10px #264d52, -5px -5px 10px #458085 !important;
        background: #356a70 !important;
        border: none !important;
        outline: none !important;
    }
    
    /* Global button focus override */
    button:focus, button:focus-visible {
        outline: none !important;
        border: none !important;
    }
    
    /* ========== OVERRIDE ALL STREAMLIT BUTTON TYPES ========== */
    /* Target all button variations including secondary, primary, etc */
    .stButton button,
    .stButton > button,
    [data-testid="baseButton-secondary"],
    [data-testid="baseButton-primary"],
    [data-testid="baseButton-minimal"],
    [data-baseweb="button"],
    div[data-testid="stButton"] > button,
    .stButton [kind="secondary"],
    .stButton [kind="primary"] {
        font-family: 'Inter', sans-serif !important;
        font-weight: 600 !important;
        background: #356a70 !important;
        background-color: #356a70 !important;
        color: #E8F4F5 !important;
        border: none !important;
        border-color: transparent !important;
        border-radius: 12px !important;
        padding: 0.75rem 1.5rem !important;
        font-size: 0.9rem !important;
        box-shadow: 5px 5px 10px #264d52, -5px -5px 10px #458085 !important;
        transition: all 0.2s ease !important;
        outline: none !important;
    }
    
    .stButton button:hover,
    .stButton > button:hover,
    [data-testid="baseButton-secondary"]:hover,
    [data-testid="baseButton-primary"]:hover,
    [data-baseweb="button"]:hover {
        box-shadow: 3px 3px 6px #264d52, -3px -3px 6px #458085 !important;
        background: #3d7a80 !important;
        background-color: #3d7a80 !important;
        color: #FFFFFF !important;
        border: none !important;
        border-color: transparent !important;
        outline: none !important;
    }
    
    .stButton button:focus,
    .stButton button:focus-visible,
    .stButton > button:focus,
    .stButton > button:focus-visible,
    [data-testid="baseButton-secondary"]:focus,
    [data-testid="baseButton-secondary"]:focus-visible,
    [data-testid="baseButton-primary"]:focus,
    [data-testid="baseButton-primary"]:focus-visible,
    [data-baseweb="button"]:focus,
    [data-baseweb="button"]:focus-visible {
        box-shadow: 5px 5px 10px #264d52, -5px -5px 10px #458085 !important;
        background: #356a70 !important;
        background-color: #356a70 !important;
        border: none !important;
        border-color: transparent !important;
        outline: none !important;
    }
    
    .stButton button:active,
    .stButton > button:active,
    [data-testid="baseButton-secondary"]:active,
    [data-testid="baseButton-primary"]:active,
    [data-baseweb="button"]:active {
        box-shadow: inset 3px 3px 6px #264d52, inset -3px -3px 6px #458085 !important;
        background: #2d5a5f !important;
        background-color: #2d5a5f !important;
        border: none !important;
        border-color: transparent !important;
        outline: none !important;
    }
    
    /* ========== FILE UPLOADER ========== */
    .stFileUploader > div > div {
        background: #356a70 !important;
        border: 2px dashed #458085 !important;
        border-radius: 16px !important;
        box-shadow: inset 3px 3px 6px #264d52, inset -3px -3px 6px #458085 !important;
    }
    
    .stFileUploader > div > div:hover {
        border-color: #00D4FF !important;
    }
    
    /* ========== INPUT FIELDS ========== */
    .stTextInput > div > div > input,
    .stNumberInput > div > div > input,
    .stTextArea > div > div > textarea {
        font-family: 'Inter', sans-serif !important;
        background: #356a70 !important;
        border: none !important;
        border-radius: 10px !important;
        color: #FFFFFF !important;
        padding: 0.75rem 1rem !important;
        box-shadow: inset 3px 3px 6px #264d52, inset -3px -3px 6px #458085 !important;
    }
    
    .stTextInput > div > div > input:focus,
    .stNumberInput > div > div > input:focus,
    .stTextArea > div > div > textarea:focus {
        box-shadow: inset 3px 3px 6px #264d52, inset -3px -3px 6px #458085, 0 0 0 2px rgba(0, 212, 255, 0.3) !important;
        outline: none !important;
    }
    
    /* Number input container */
    .stNumberInput > div > div {
        background: #356a70 !important;
        border: none !important;
        gap: 8px !important;
    }
    
    /* Number input wrapper - add spacing */
    .stNumberInput > div {
        background: #356a70 !important;
    }
    
    /* Number input buttons - more spacing and better look */
    .stNumberInput button {
        background: #356a70 !important;
        border: none !important;
        box-shadow: 3px 3px 6px #264d52, -3px -3px 6px #458085 !important;
        border-radius: 10px !important;
        min-width: 36px !important;
        min-height: 36px !important;
        margin: 0 4px !important;
        color: #E8F4F5 !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
    }
    
    .stNumberInput button:hover {
        box-shadow: 2px 2px 4px #264d52, -2px -2px 4px #458085 !important;
        background: #3d7a80 !important;
        color: #FFFFFF !important;
    }
    
    .stNumberInput button:active {
        box-shadow: inset 2px 2px 4px #264d52, inset -2px -2px 4px #458085 !important;
        background: #2d5a5f !important;
    }
    
    /* Number input - the actual input field */
    .stNumberInput input {
        background: #356a70 !important;
        border: none !important;
        border-radius: 10px !important;
        box-shadow: inset 3px 3px 6px #264d52, inset -3px -3px 6px #458085 !important;
        color: #FFFFFF !important;
        font-weight: 500 !important;
        text-align: center !important;
        margin: 0 8px !important;
    }
    
    /* Step buttons container */
    [data-testid="stNumberInput-StepUp"],
    [data-testid="stNumberInput-StepDown"] {
        margin: 0 2px !important;
    }
    
    /* ========== SELECT BOX ========== */
    .stSelectbox > div > div {
        background: #356a70 !important;
        border: none !important;
        border-radius: 10px !important;
        box-shadow: 3px 3px 6px #264d52, -3px -3px 6px #458085 !important;
    }
    
    /* ========== SLIDER ========== */
    .stSlider > div > div > div > div {
        background: #356a70 !important;
        border: none !important;
        box-shadow: 3px 3px 6px #264d52, -3px -3px 6px #458085 !important;
        border-radius: 50% !important;
    }
    
    /* Slider filled track */
    .stSlider [data-baseweb="slider"] [data-testid="stThumbValue"] {
        color: #E8F4F5 !important;
    }
    
    /* ========== METRICS ========== */
    [data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace !important;
        font-weight: 600 !important;
        font-size: 1.5rem !important;
        color: #FFFFFF !important;
    }
    
    [data-testid="stMetricLabel"] {
        font-family: 'Inter', sans-serif !important;
        font-weight: 600 !important;
        color: #A8C8CB !important;
        text-transform: uppercase !important;
        font-size: 0.7rem !important;
        letter-spacing: 0.1em !important;
    }
    
    [data-testid="metric-container"] {
        background: #356a70 !important;
        border-radius: 12px !important;
        padding: 1rem !important;
        box-shadow: 4px 4px 8px #264d52, -4px -4px 8px #458085 !important;
    }
    
    /* ========== EXPANDER ========== */
    .streamlit-expanderHeader {
        font-family: 'Inter', sans-serif !important;
        font-weight: 600 !important;
        background: #356a70 !important;
        border-radius: 12px !important;
        color: #E8F4F5 !important;
        box-shadow: 4px 4px 8px #264d52, -4px -4px 8px #458085 !important;
    }
    
    .streamlit-expanderContent {
        background: #356a70 !important;
        border: none !important;
        border-radius: 0 0 12px 12px !important;
        padding: 1rem !important;
        box-shadow: inset 3px 3px 6px #264d52, inset -3px -3px 6px #458085 !important;
    }
    
    /* ========== TABS ========== */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px !important;
        background: #356a70 !important;
        padding: 6px !important;
        border-radius: 14px !important;
        box-shadow: inset 3px 3px 6px #264d52, inset -3px -3px 6px #458085 !important;
    }
    
    .stTabs [data-baseweb="tab"] {
        font-family: 'Inter', sans-serif !important;
        font-weight: 500 !important;
        background: transparent !important;
        border-radius: 10px !important;
        color: #A8C8CB !important;
        padding: 0.6rem 1.2rem !important;
        border: none !important;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        color: #E8F4F5 !important;
    }
    
    .stTabs [aria-selected="true"] {
        background: #356a70 !important;
        color: #FFFFFF !important;
        box-shadow: 3px 3px 6px #264d52, -3px -3px 6px #458085 !important;
        font-weight: 600 !important;
    }
    
    /* ========== RADIO BUTTONS ========== */
    .stRadio > div {
        background: #356a70 !important;
        border-radius: 12px !important;
        padding: 0.75rem !important;
        box-shadow: inset 3px 3px 6px #264d52, inset -3px -3px 6px #458085 !important;
    }
    
    .stRadio label {
        color: #E8F4F5 !important;
    }
    
    /* ========== FORCE BACKGROUND ON ALL CONTAINERS ========== */
    div[data-testid="column"], 
    div[data-testid="stVerticalBlockBorderWrapper"],
    .element-container,
    .stForm,
    [data-testid="stForm"] {
        background: #356a70 !important;
    }
    
    /* Expander specific */
    details, summary {
        background: #356a70 !important;
    }
    
    /* Widget containers */
    [data-testid="stWidgetLabel"] {
        background: transparent !important;
    }
    
    /* Caption and small text */
    .stCaption, small, .caption {
        color: #A8C8CB !important;
    }
    
    /* ========== METRICS - Neumorphic ========== */
    [data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace !important;
        font-weight: 600 !important;
        font-size: 1.8rem !important;
        color: var(--text-dark) !important;
    }
    
    [data-testid="stMetricLabel"] {
        font-family: 'Inter', sans-serif !important;
        font-weight: 600 !important;
        color: var(--text-muted) !important;
        text-transform: uppercase !important;
        font-size: 0.75rem !important;
        letter-spacing: 0.1em !important;
    }
    
    /* Metric container */
    [data-testid="metric-container"] {
        background: var(--bg-base) !important;
        border-radius: 16px !important;
        padding: 1rem !important;
        box-shadow: var(--neu-shadow-out-sm) !important;
    }
    
    /* ========== EXPANDER - Neumorphic ========== */
    .streamlit-expanderHeader {
        font-family: 'Inter', sans-serif !important;
        font-weight: 600 !important;
        background: var(--bg-base) !important;
        border-radius: 16px !important;
        color: var(--text-primary) !important;
        box-shadow: var(--neu-shadow-out-sm) !important;
        transition: all 0.2s ease !important;
    }
    
    .streamlit-expanderHeader:hover {
        box-shadow: var(--neu-shadow-out) !important;
    }
    
    .streamlit-expanderContent {
        background: var(--bg-base) !important;
        border: none !important;
        border-radius: 0 0 16px 16px !important;
        padding: 1.25rem !important;
        box-shadow: var(--neu-shadow-in) !important;
    }
    
    /* ========== TABS - Neumorphic ========== */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px !important;
        background: var(--bg-base) !important;
        padding: 8px !important;
        border-radius: 18px !important;
        box-shadow: var(--neu-shadow-in) !important;
    }
    
    .stTabs [data-baseweb="tab"] {
        font-family: 'Inter', sans-serif !important;
        font-weight: 500 !important;
        background: transparent !important;
        border-radius: 12px !important;
        color: var(--text-secondary) !important;
        padding: 0.75rem 1.5rem !important;
        transition: all 0.2s ease !important;
        border: none !important;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        color: var(--text-primary) !important;
        background: var(--bg-light) !important;
    }
    
    .stTabs [aria-selected="true"] {
        background: var(--bg-base) !important;
        color: var(--text-dark) !important;
        box-shadow: var(--neu-shadow-out-sm) !important;
        font-weight: 600 !important;
    }
    
    /* ========== ALERTS ========== */
    .stSuccess, .stWarning, .stError, .stInfo {
        background: #356a70 !important;
        border: none !important;
        border-radius: 12px !important;
        box-shadow: 4px 4px 8px #264d52, -4px -4px 8px #458085 !important;
    }
    
    .stSuccess { border-left: 4px solid #10B981 !important; }
    .stWarning { border-left: 4px solid #F59E0B !important; }
    .stError { border-left: 4px solid #EF4444 !important; }
    .stInfo { border-left: 4px solid #3B82F6 !important; }
    
    /* ========== CODE BLOCKS ========== */
    .stCodeBlock, pre {
        background: #356a70 !important;
        border: none !important;
        border-radius: 12px !important;
        box-shadow: inset 3px 3px 6px #264d52, inset -3px -3px 6px #458085 !important;
    }
    
    code {
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.85rem !important;
        color: #E8F4F5 !important;
    }
    
    /* ========== SIDEBAR ========== */
    [data-testid="stSidebar"], [data-testid="stSidebar"] > div {
        background: #356a70 !important;
        box-shadow: 6px 0 12px #264d52 !important;
    }
    
    /* ========== DIVIDER ========== */
    hr {
        border: none !important;
        height: 2px !important;
        background: #356a70 !important;
        box-shadow: inset 1px 1px 2px #264d52, inset -1px -1px 2px #458085 !important;
        margin: 1.5rem 0 !important;
        border-radius: 2px !important;
    }
    
    /* ========== SPINNER ========== */
    .stSpinner > div {
        border-top-color: #00D4FF !important;
    }
    
    /* ========== PROGRESS BAR ========== */
    .stProgress > div > div {
        background: #356a70 !important;
        box-shadow: inset 2px 2px 4px #264d52, inset -2px -2px 4px #458085 !important;
        border-radius: 10px !important;
    }
    
    .stProgress > div > div > div > div {
        background: linear-gradient(135deg, #00D4FF 0%, #7C3AED 100%) !important;
        border-radius: 10px !important;
    }
    
    /* ========== CHECKBOX ========== */
    .stCheckbox label {
        color: #E8F4F5 !important;
    }
    
    /* ========== DATA FRAMES ========== */
    .stDataFrame {
        background: #356a70 !important;
        border-radius: 12px !important;
        box-shadow: inset 3px 3px 6px #264d52, inset -3px -3px 6px #458085 !important;
    }
    
    /* ========== IMAGE CONTAINER ========== */
    .stImage > img {
        border-radius: 12px !important;
    }
    
    /* ========== COLOR PICKER ========== */
    .stColorPicker > div > div {
        background: #356a70 !important;
        border-radius: 10px !important;
        box-shadow: 3px 3px 6px #264d52, -3px -3px 6px #458085 !important;
    }
    
    /* ========== MULTISELECT ========== */
    .stMultiSelect > div > div {
        background: #356a70 !important;
        border: none !important;
        border-radius: 10px !important;
        box-shadow: inset 3px 3px 6px #264d52, inset -3px -3px 6px #458085 !important;
    }
    
    /* ========== RESPONSIVE ========== */
    @media (max-width: 768px) {
        .main-header {
            font-size: 2rem;
        }
        
        .main .block-container {
            padding: 1rem 1.5rem;
        }
        
        .modern-card, .glass-card, .stat-card {
            padding: 1rem;
            border-radius: 14px;
            box-shadow: 4px 4px 8px #264d52, -4px -4px 8px #458085;
        }
    }
    
    /* ========== FINAL OVERRIDE - ABSOLUTE FORCE ========== */
    .stApp [data-testid="stAppViewContainer"] {
        background: #356a70 !important;
    }
    
    div[class*="stApp"], div[class*="main"], div[class*="block"] {
        background: #356a70 !important;
    }
    
    /* Override any white backgrounds */
    [style*="background: white"],
    [style*="background-color: white"],
    [style*="background: rgb(255"],
    [style*="background-color: rgb(255"] {
        background: #356a70 !important;
        background-color: #356a70 !important;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# HEADER SECTION - Neumorphic Design
# ============================================================
st.markdown('''
<div style="margin-bottom: 2rem; padding: 1.75rem; background: #356a70; border-radius: 20px; box-shadow: 6px 6px 12px #264d52, -6px -6px 12px #458085;">
    <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 1.5rem;">
        <div>
            <h1 class="main-header">Innovate<span>AI</span></h1>
        </div>
        <div style="display: flex; gap: 0.75rem; flex-wrap: wrap; margin-top: 0.5rem;">
            <span class="badge blue">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor">
                    <path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm-2 15l-5-5 1.41-1.41L10 14.17l7.59-7.59L19 8l-9 9z"/>
                </svg>
                Precision
            </span>
            <span class="badge green">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor">
                    <path d="M19.35 10.04C18.67 6.59 15.64 4 12 4 9.11 4 6.6 5.64 5.35 8.04 2.34 8.36 0 10.91 0 14c0 3.31 2.69 6 6 6h13c2.76 0 5-2.24 5-5 0-2.64-2.05-4.78-4.65-4.96z"/>
                </svg>
                AI-Enhanced
            </span>
            <span class="badge purple">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor">
                    <path d="M12 4.5C7 4.5 2.73 7.61 1 12c1.73 4.39 6 7.5 11 7.5s9.27-3.11 11-7.5c-1.73-4.39-6-7.5-11-7.5zM12 17c-2.76 0-5-2.24-5-5s2.24-5 5-5 5 2.24 5 5-2.24 5-5 5zm0-8c-1.66 0-3 1.34-3 3s1.34 3 3 3 3-1.34 3-3-1.34-3-3-3z"/>
                </svg>
                Real-time
            </span>
        </div>
    </div>
</div>
''', unsafe_allow_html=True)

# ============================================================
# FILE UPLOAD SECTION
# This creates the file uploader widget that accepts images and SVGs
# ============================================================
st.markdown("### 📁 Upload Your Design")
st.markdown("Upload an image (PNG, JPG, JPEG) or SVG file to get started.")

# Create the file uploader
# - type: specifies which file types are allowed
# - The uploader returns the file data when a file is selected
uploaded_file = st.file_uploader(
    "Choose a file",
    type=["png", "jpg", "jpeg", "svg"],
    help="Supported formats: PNG, JPG, JPEG, SVG"
)

# ============================================================
# DPI SETTING
# DPI (Dots Per Inch) determines how pixels map to real-world size
# ============================================================
st.markdown("### ⚙️ Settings")

# Default DPI value - 96 is standard for most screens
# User can adjust this based on their image source
DEFAULT_DPI = 96

dpi = st.slider(
    "DPI (Dots Per Inch)",
    min_value=72,
    max_value=600,
    value=DEFAULT_DPI,
    step=1,
    help="DPI determines how pixels convert to real-world size. Common values: 72 (web), 96 (screen), 150-300 (print)"
)
# Show explanation of current DPI setting
st.caption(f"📐 At {dpi} DPI: 1 inch = {dpi} pixels = 25.4 mm")

# ============================================================
# FILE PREVIEW SECTION
# This displays the uploaded file and its information
# ============================================================
if uploaded_file is not None:
    # Get file details
    file_name = uploaded_file.name
    file_size = uploaded_file.size
    file_type = uploaded_file.type

    # Display file information
    st.markdown("---")
    st.markdown("### 🖼️ Preview")

    # Show file details in a nice format
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("File Name", file_name)
    with col2:
        st.metric("File Size", f"{file_size / 1024:.1f} KB")
    with col3:
        st.metric("File Type", file_type.split('/')[-1].upper())

    st.markdown("")

    # Display the preview based on file type
    if file_type == "image/svg+xml":
        # For SVG files: read as text and display
        svg_content = uploaded_file.read().decode("utf-8")

        # Try to extract dimensions from SVG
        svg_width, svg_height = parse_svg_dimensions(svg_content)

        # ============================================================
        # SVG SIZE INFORMATION
        # ============================================================
        if svg_width and svg_height:
            st.markdown("#### 📏 Size Information")

            # Calculate mm sizes
            width_mm = pixels_to_mm(svg_width, dpi)
            height_mm = pixels_to_mm(svg_height, dpi)

            size_col1, size_col2 = st.columns(2)

            with size_col1:
                st.markdown(
                    f"""
                    <div class="stat-card">
                        <p class="stat-label">SVG SIZE</p>
                        <p class="stat-value" style="background: linear-gradient(135deg, #00D4FF, #7C3AED); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">{svg_width:.0f} × {svg_height:.0f}</p>
                        <p style="color: #A8C8CB; margin: 0; font-size: 0.85rem;">units (pixels/points)</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with size_col2:
                st.markdown(
                    f"""
                    <div class="stat-card">
                        <p class="stat-label">REAL-WORLD SIZE (at {dpi} DPI)</p>
                        <p class="stat-value" style="background: linear-gradient(135deg, #68D391, #48BB78); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">{width_mm:.1f} × {height_mm:.1f}</p>
                        <p style="color: #A8C8CB; margin: 0; font-size: 0.85rem;">millimeters</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.markdown("")
        else:
            st.info(
                "ℹ️ SVG dimensions could not be determined. SVG files are scalable - size depends on how they're rendered.")

        st.markdown("")

        # Display SVG in a container with proper sizing
        st.markdown(
            f"""
            <div style="
                background: #356a70;
                border-radius: 16px;
                padding: 2rem;
                display: flex;
                justify-content: center;
                align-items: center;
                min-height: 300px;
                box-shadow: inset 4px 4px 8px #264d52, inset -4px -4px 8px #458085;
            ">
                {svg_content}
            </div>
            """,
            unsafe_allow_html=True
        )

        # Show success message
        st.success("✅ SVG file loaded successfully!")

        # Store SVG content and dimensions for G-code generation
        st.session_state['is_raster_image'] = False
        st.session_state['is_svg'] = True
        st.session_state['svg_content'] = svg_content
        st.session_state['current_dpi'] = dpi
        if svg_width and svg_height:
            st.session_state['svg_width_mm'] = pixels_to_mm(svg_width, dpi)
            st.session_state['svg_height_mm'] = pixels_to_mm(svg_height, dpi)

    else:
        # For image files (PNG, JPG, JPEG): use PIL to open and display
        image = Image.open(uploaded_file)

        # Get image dimensions in pixels
        width_px, height_px = image.size

        # Calculate real-world size in millimeters using the DPI setting
        width_mm = pixels_to_mm(width_px, dpi)
        height_mm = pixels_to_mm(height_px, dpi)

        # ============================================================
        # SIZE INFORMATION DISPLAY
        # Shows both pixel dimensions and real-world mm dimensions
        # ============================================================
        st.markdown("#### 📏 Size Information")

        # Create columns for pixel and mm sizes
        size_col1, size_col2 = st.columns(2)

        with size_col1:
            st.markdown(
                f"""
                <div class="stat-card">
                    <p class="stat-label">PIXEL SIZE</p>
                    <p class="stat-value" style="background: linear-gradient(135deg, #00D4FF, #7C3AED); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">{width_px} × {height_px}</p>
                    <p style="color: #A8C8CB; margin: 0; font-size: 0.85rem;">pixels</p>
                </div>
                """,
                unsafe_allow_html=True
            )

        with size_col2:
            st.markdown(
                f"""
                <div class="stat-card">
                    <p class="stat-label">REAL-WORLD SIZE (at {dpi} DPI)</p>
                    <p class="stat-value" style="background: linear-gradient(135deg, #68D391, #48BB78); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">{width_mm:.1f} × {height_mm:.1f}</p>
                    <p style="color: #A8C8CB; margin: 0; font-size: 0.85rem;">millimeters</p>
                </div>
                """,
                unsafe_allow_html=True
            )

        # Show the calculation explanation
        st.markdown("")
        with st.expander("🧮 How is the size calculated?"):
            st.markdown(
                f"""
                **The Formula:**
                ```
                millimeters = (pixels ÷ DPI) × 25.4
                ```
                
                **What this means:**
                1. **DPI** = Dots Per Inch (currently set to **{dpi}**)
                2. **25.4** = Number of millimeters in 1 inch
                
                **Your calculation:**
                - Width: ({width_px} ÷ {dpi}) × 25.4 = **{width_mm:.2f} mm**
                - Height: ({height_px} ÷ {dpi}) × 25.4 = **{height_mm:.2f} mm**
                
                **💡 Tip:** Adjust the DPI slider above if you know the actual DPI of your source image. 
                Higher DPI = smaller real-world size. Lower DPI = larger real-world size.
                """
            )

        st.markdown("")

        # Display the image with a reasonable max width
        st.image(image, use_container_width=True)

        # Show success message
        st.success("✅ Image loaded successfully!")

        # Store dimensions for AI analysis (used below)
        design_width_mm = width_mm
        design_height_mm = height_mm

        # Store the image in session state for G-code generation
        st.session_state['current_image'] = image
        st.session_state['current_dpi'] = dpi
        st.session_state['is_raster_image'] = True

    # ============================================================
    # AI MACHINING ANALYSIS SECTION
    # This section appears after any file is uploaded with known dimensions
    # ============================================================

    # Check if we have dimensions (either from image or SVG)
    if 'design_width_mm' not in dir():
        # For SVG, use the svg dimensions if available
        if file_type == "image/svg+xml" and svg_width and svg_height:
            design_width_mm = pixels_to_mm(svg_width, dpi)
            design_height_mm = pixels_to_mm(svg_height, dpi)
        else:
            design_width_mm = None
            design_height_mm = None

    if design_width_mm and design_height_mm:
        st.markdown("---")
        st.markdown("### 🤖 AI Machining Analysis")
        st.markdown(
            "Get AI-powered suggestions for CNC machining parameters tailored to your design.")

        # Material selection dropdown
        materials = [
            "Wood - Softwood (Pine, Cedar)",
            "Wood - Hardwood (Oak, Maple, Walnut)",
            "Wood - Plywood/MDF",
            "Plastic - Acrylic",
            "Plastic - PVC/HDPE",
            "Plastic - Delrin/Acetal",
            "Aluminum (6061)",
            "Brass",
            "Copper",
            "Carbon Fiber",
            "PCB/FR4",
            "Foam (EVA/XPS)"
        ]

        col_mat, col_desc = st.columns([1, 2])

        with col_mat:
            selected_material = st.selectbox(
                "Select Material",
                materials,
                help="Choose the material you plan to machine"
            )

        with col_desc:
            design_description = st.text_input(
                "Describe your project",
                placeholder="e.g., Engraving a logo, cutting out a shape, carving a relief...",
                help="Brief description of what you want to create"
            )

        # Analyze button
        analyze_clicked = st.button(
            "🔍 Analyze Design",
            type="primary",
            use_container_width=True,
            disabled=not design_description  # Disabled if no description
        )

        if not design_description:
            st.caption(
                "⚠️ Please enter a project description to enable analysis")

        # Handle the analysis
        if analyze_clicked and design_description:
            with st.spinner("🧠 AI is analyzing your design..."):
                # Call the OpenAI API
                suggestions = get_machining_suggestions(
                    material=selected_material,
                    width_mm=design_width_mm,
                    height_mm=design_height_mm,
                    description=design_description
                )

            # Check for errors
            if "error" in suggestions:
                st.error(f"❌ {suggestions['error']}")
            else:
                # Display the results nicely
                st.markdown("#### ✅ Recommended Machining Parameters")

                # Create parameter cards in a grid
                param_col1, param_col2, param_col3 = st.columns(3)

                with param_col1:
                    st.markdown(
                        f"""
                        <div class="stat-card" style="text-align: center; margin-bottom: 1rem;">
                            <p class="stat-label">🔧 TOOL TYPE</p>
                            <p style="background: linear-gradient(135deg, #00D4FF, #7C3AED); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 1.2rem; font-weight: 700; margin: 0.3rem 0;">
                                {suggestions.get('tool_type', 'N/A')}
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        f"""
                        <div class="stat-card" style="text-align: center;">
                            <p class="stat-label">📏 TOOL DIAMETER</p>
                            <p style="background: linear-gradient(135deg, #00D4FF, #7C3AED); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 1.2rem; font-weight: 700; margin: 0.3rem 0;">
                                {suggestions.get('tool_diameter', 'N/A')}
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                with param_col2:
                    st.markdown(
                        f"""
                        <div class="stat-card" style="text-align: center; margin-bottom: 1rem;">
                            <p class="stat-label">⚡ SPINDLE SPEED</p>
                            <p style="background: linear-gradient(135deg, #F6AD55, #ED8936); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 1.2rem; font-weight: 700; margin: 0.3rem 0;">
                                {suggestions.get('spindle_speed', 'N/A')}
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        f"""
                        <div class="stat-card" style="text-align: center;">
                            <p class="stat-label">🚀 FEED RATE</p>
                            <p style="background: linear-gradient(135deg, #F6AD55, #ED8936); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 1.2rem; font-weight: 700; margin: 0.3rem 0;">
                                {suggestions.get('feed_rate', 'N/A')}
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                with param_col3:
                    st.markdown(
                        f"""
                        <div class="stat-card" style="text-align: center; margin-bottom: 1rem;">
                            <p class="stat-label">📐 DEPTH/PASS</p>
                            <p style="background: linear-gradient(135deg, #9B59FF, #7C3AED); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 1.2rem; font-weight: 700; margin: 0.3rem 0;">
                                {suggestions.get('depth_per_pass', 'N/A')}
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        f"""
                        <div class="stat-card" style="text-align: center;">
                            <p class="stat-label">🔄 NUM PASSES</p>
                            <p style="background: linear-gradient(135deg, #9B59FF, #7C3AED); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 1.2rem; font-weight: 700; margin: 0.3rem 0;">
                                {suggestions.get('num_passes', 'N/A')}
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                # Strategy description
                st.markdown("")
                st.markdown(
                    f"""
                    <div class="modern-card">
                        <p class="stat-label" style="margin-bottom: 0.75rem;">📋 MACHINING STRATEGY</p>
                        <p style="color: #E8F4F5; margin: 0; line-height: 1.7; font-size: 0.95rem;">
                            {suggestions.get('strategy', 'No strategy provided')}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                # Show raw response in expander for transparency
                with st.expander("🔍 View full AI response"):
                    st.code(suggestions.get('raw_response',
                            'No response'), language=None)

                # Store suggestions in session state for G-code generation
                st.session_state['machining_suggestions'] = suggestions

    # ============================================================
    # G-CODE GENERATION SECTION
    # Generate toolpaths and G-code from the design
    # Supports both raster images (PNG, JPG) and SVG files
    # ============================================================

    # Check if we have AI suggestions and either a raster image or SVG
    has_raster = st.session_state.get(
        'is_raster_image', False) and st.session_state.get('current_image')
    has_svg = st.session_state.get(
        'is_svg', False) and st.session_state.get('svg_content')

    if st.session_state.get('machining_suggestions') and (has_raster or has_svg):

        st.markdown("---")
        st.markdown("### 🛠️ Generate G-Code")

        # Show which format is being used
        if has_svg:
            st.markdown(
                "Convert your **SVG vector design** into CNC toolpaths and downloadable G-code.")
            st.caption(
                "✨ SVG files produce cleaner toolpaths since they're already vector-based!")
        else:
            st.markdown(
                "Convert your **raster design** into CNC toolpaths and downloadable G-code.")
            st.caption(
                "💡 Tip: For best results, use a black shape on a white background.")

        # Get the stored suggestions
        suggestions = st.session_state['machining_suggestions']

        # Parse numeric values from suggestions
        try:
            tool_diam_str = suggestions.get('tool_diameter', '3')
            tool_diameter = float(re.search(r'[\d.]+', tool_diam_str).group())
        except:
            tool_diameter = 3.0

        try:
            feed_str = suggestions.get('feed_rate', '500')
            feed_rate = float(re.search(r'[\d.]+', feed_str).group())
        except:
            feed_rate = 500.0

        try:
            spindle_str = suggestions.get('spindle_speed', '8000')
            spindle_speed = int(re.search(r'[\d]+', spindle_str).group())
        except:
            spindle_speed = 8000

        try:
            depth_str = suggestions.get('depth_per_pass', '0.5')
            depth_per_pass = float(re.search(r'[\d.]+', depth_str).group())
        except:
            depth_per_pass = 0.5

        try:
            passes_str = suggestions.get('num_passes', '3')
            num_passes = int(re.search(r'[\d]+', passes_str).group())
        except:
            num_passes = 3

        # Display the parameters that will be used
        st.markdown("**Parameters from AI analysis:**")
        param_cols = st.columns(5)
        param_cols[0].metric("Tool ⌀", f"{tool_diameter} mm")
        param_cols[1].metric("Feed", f"{feed_rate} mm/min")
        param_cols[2].metric("Spindle", f"{spindle_speed} RPM")
        param_cols[3].metric("Depth/Pass", f"{depth_per_pass} mm")
        param_cols[4].metric("Passes", str(num_passes))

        st.markdown("")

        # Generate G-code button
        generate_gcode_clicked = st.button(
            "⚡ Generate G-Code",
            type="primary",
            use_container_width=True
        )

        if generate_gcode_clicked:
            with st.spinner("🔄 Extracting paths and generating G-code..."):
                current_dpi = st.session_state.get('current_dpi', 96)
                contours = []

                if has_svg:
                    # Extract paths from SVG
                    svg_content = st.session_state['svg_content']
                    target_width = st.session_state.get('svg_width_mm')
                    target_height = st.session_state.get('svg_height_mm')

                    contours = extract_paths_from_svg(
                        svg_content,
                        current_dpi,
                        target_width_mm=target_width,
                        target_height_mm=target_height
                    )
                else:
                    # Extract contours from raster image
                    current_image = st.session_state['current_image']
                    contours = extract_contours_from_image(
                        current_image, current_dpi)

                if not contours:
                    if has_svg:
                        st.error(
                            "❌ No paths detected in SVG! Make sure your SVG contains path, rect, circle, or polygon elements.")
                    else:
                        st.error(
                            "❌ No shapes detected! Make sure your image has a black shape on a white background.")
                else:
                    # Generate the G-code
                    gcode = generate_gcode(
                        contours_mm=contours,
                        tool_diameter=tool_diameter,
                        feed_rate=feed_rate,
                        spindle_speed=spindle_speed,
                        depth_per_pass=depth_per_pass,
                        num_passes=num_passes
                    )

                    # Store G-code in session state
                    st.session_state['generated_gcode'] = gcode
                    st.session_state['generated_contours'] = contours
                    st.session_state['gcode_source'] = 'svg' if has_svg else 'raster'

                    st.success(
                        f"✅ G-code generated! Found {len(contours)} path(s).")

        # Display results if G-code was generated
        if st.session_state.get('generated_gcode'):
            gcode = st.session_state['generated_gcode']
            contours = st.session_state['generated_contours']
            gcode_source = st.session_state.get('gcode_source', 'raster')

            # ============================================================
            # 2D TOOLPATH PREVIEW
            # Shows X vs Y plot of the exact path the tool will follow
            # ============================================================
            st.markdown("#### 🗺️ 2D Toolpath Preview")
            st.caption(
                "This shows the exact X/Y path your CNC tool will follow. Verify this looks correct before sending to your machine!")

            # Create the 2D plot
            toolpath_fig = create_toolpath_plot(contours, tool_diameter)
            st.pyplot(toolpath_fig)
            plt.close(toolpath_fig)  # Clean up memory

            # Show bounding box info
            all_x = [p[0] for c in contours for p in c]
            all_y = [p[1] for c in contours for p in c]
            if all_x and all_y:
                bbox_col1, bbox_col2, bbox_col3, bbox_col4 = st.columns(4)
                bbox_col1.metric("X Min", f"{min(all_x):.1f} mm")
                bbox_col2.metric("X Max", f"{max(all_x):.1f} mm")
                bbox_col3.metric("Y Min", f"{min(all_y):.1f} mm")
                bbox_col4.metric("Y Max", f"{max(all_y):.1f} mm")

            st.markdown("---")

            # Create two columns: overlay preview (for raster) and G-code
            preview_col, gcode_col = st.columns(2)

            with preview_col:
                # Show overlay preview for raster images
                if gcode_source == 'raster' and st.session_state.get('current_image'):
                    st.markdown("#### 🖼️ Overlay on Original")
                    current_image = st.session_state['current_image']
                    current_dpi = st.session_state.get('current_dpi', 96)
                    preview_image = create_toolpath_preview(
                        current_image, contours, current_dpi)
                    st.image(
                        preview_image, caption="Red lines overlaid on your design", use_container_width=True)
                else:
                    st.markdown("#### 📋 Path Details")
                    # Show path info for SVG
                    for i, contour in enumerate(contours[:8]):
                        st.markdown(f"**Path {i+1}:** {len(contour)} points")
                    if len(contours) > 8:
                        st.caption(f"... and {len(contours) - 8} more paths")

            with gcode_col:
                st.markdown("#### 📄 G-Code Output")
                st.text_area(
                    "Generated G-Code",
                    gcode,
                    height=300,
                    label_visibility="collapsed"
                )

                # Download button
                st.download_button(
                    label="📥 Download G-Code (.nc)",
                    data=gcode,
                    file_name="innovateai_toolpath.nc",
                    mime="text/plain",
                    use_container_width=True
                )

            # Show statistics
            st.markdown("---")
            st.markdown("#### 📊 Toolpath Statistics")

            total_points = sum(len(c) for c in contours)
            total_depth = depth_per_pass * num_passes

            stat_cols = st.columns(4)
            stat_cols[0].metric("Paths Detected", len(contours))
            stat_cols[1].metric("Total Points", total_points)
            stat_cols[2].metric("Total Depth", f"{total_depth} mm")
            stat_cols[3].metric("G-Code Lines", len(gcode.split('\n')))

            # ============================================================
            # GRBL CONNECTION & SEND G-CODE
            # Connect to CNC machine and send G-code directly
            # ============================================================
            st.markdown("---")
            st.markdown("### 🔌 Send to CNC Machine")
            st.caption(
                "Connect to your 3018 Pro Ultra via USB and send G-code directly.")

            # List available serial ports
            available_ports = list_serial_ports()

            if not available_ports:
                st.warning(
                    "⚠️ No serial ports detected. Make sure your CNC is connected via USB.")
            else:
                # Create port selection dropdown
                port_options = [
                    f"{p['device']} - {p['description']}" for p in available_ports]
                port_devices = [p['device'] for p in available_ports]

                col_port, col_baud = st.columns([3, 1])

                with col_port:
                    selected_port_idx = st.selectbox(
                        "Select Serial Port",
                        range(len(port_options)),
                        format_func=lambda x: port_options[x],
                        help="Choose the port your CNC is connected to"
                    )
                    selected_port = port_devices[selected_port_idx]

                with col_baud:
                    baud_rate = st.selectbox(
                        "Baud Rate",
                        [115200, 9600, 57600, 38400],
                        index=0,
                        help="115200 is standard for most GRBL controllers"
                    )

                # Connection controls
                conn_col1, conn_col2, conn_col3 = st.columns(3)

                with conn_col1:
                    test_connection = st.button(
                        "🔍 Test Connection", use_container_width=True)

                with conn_col2:
                    get_status = st.button(
                        "📊 Get Status (?)", use_container_width=True)

                with conn_col3:
                    get_settings = st.button(
                        "⚙️ Get Settings ($$)", use_container_width=True)

                # Handle test connection
                if test_connection:
                    with st.spinner("Connecting to GRBL..."):
                        ser, message = connect_to_grbl(
                            selected_port, baud_rate)
                        if ser:
                            st.success(
                                f"✅ Connected!\n\n**Response:**\n```\n{message}\n```")
                            close_grbl_connection(ser)
                        else:
                            st.error(f"❌ Connection failed: {message}")

                # Handle status query
                if get_status:
                    with st.spinner("Getting status..."):
                        ser, message = connect_to_grbl(
                            selected_port, baud_rate)
                        if ser:
                            success, response = send_grbl_command(ser, "?")
                            if success:
                                st.success(f"✅ Status:\n```\n{response}\n```")
                            else:
                                st.error(f"❌ Error: {response}")
                            close_grbl_connection(ser)
                        else:
                            st.error(f"❌ Connection failed: {message}")

                # Handle settings query
                if get_settings:
                    with st.spinner("Getting GRBL settings..."):
                        ser, message = connect_to_grbl(
                            selected_port, baud_rate)
                        if ser:
                            success, response = send_grbl_command(ser, "$$")
                            if success:
                                st.success(
                                    f"✅ GRBL Settings:\n```\n{response}\n```")
                            else:
                                st.error(f"❌ Error: {response}")
                            close_grbl_connection(ser)
                        else:
                            st.error(f"❌ Connection failed: {message}")

                # ============================================================
                # ENHANCED G-CODE SENDER
                # Send G-code with progress tracking and pause/resume
                # ============================================================
                st.markdown("---")
                st.markdown("#### 🚀 G-Code Sender")

                # Safety warning
                st.warning("⚠️ **SAFETY FIRST!** Before sending G-code:\n"
                           "- Ensure the work area is clear\n"
                           "- Check that the workpiece is securely clamped\n"
                           "- Verify the tool is properly installed\n"
                           "- Keep your hands away from the machine")

                # ============================================================
                # PRE-JOB ALIGNMENT CHECK REMINDER
                # ============================================================
                alignment_status = st.session_state.get('alignment_ok', None)

                if alignment_status is None:
                    st.info(
                        "💡 **Tip:** Run an alignment check (in Camera Monitor section below) before starting the job to ensure your workpiece is positioned correctly.")
                elif alignment_status:
                    st.success(
                        "✅ **Alignment Check:** PASSED - Workpiece is properly aligned.")
                else:
                    st.error("❌ **Alignment Check:** FAILED - Workpiece is misaligned!\n\n"
                             "Please scroll down to the Camera Monitor section and fix the alignment before proceeding.")

                    # Show quick link to alignment section
                    st.markdown(
                        "[↓ Go to Alignment Check](#workpiece-alignment-check)")

                # Initialize session state for job tracking
                if 'gcode_job_status' not in st.session_state:
                    st.session_state.gcode_job_status = 'idle'
                if 'gcode_job_progress' not in st.session_state:
                    st.session_state.gcode_job_progress = None

                confirm_send = st.checkbox(
                    "✅ I confirm the machine is ready and the area is safe",
                    key="safety_confirm",
                    # Disable if alignment failed
                    disabled=(alignment_status == False)
                )

                if alignment_status == False:
                    st.caption(
                        "⚠️ Safety confirmation disabled until alignment is fixed or overridden.")

                if confirm_send:
                    # Job control buttons
                    btn_col1, btn_col2, btn_col3, btn_col4 = st.columns(4)

                    with btn_col1:
                        start_job = st.button(
                            "▶️ START JOB",
                            type="primary",
                            use_container_width=True,
                            disabled=st.session_state.gcode_job_status == 'running'
                        )

                    with btn_col2:
                        pause_job = st.button(
                            "⏸️ PAUSE",
                            use_container_width=True,
                            disabled=st.session_state.gcode_job_status != 'running'
                        )

                    with btn_col3:
                        resume_job = st.button(
                            "▶️ RESUME",
                            use_container_width=True,
                            disabled=st.session_state.gcode_job_status != 'paused'
                        )

                    with btn_col4:
                        stop_job = st.button(
                            "⏹️ STOP",
                            use_container_width=True,
                            disabled=st.session_state.gcode_job_status not in [
                                'running', 'paused']
                        )

                    # Progress display area
                    st.markdown("---")

                    # Status indicator
                    status_colors = {
                        'idle': '⚪',
                        'running': '🟢',
                        'paused': '🟡',
                        'completed': '✅',
                        'error': '🔴',
                        'stopped': '⏹️'
                    }

                    status_container = st.container()
                    progress_bar_placeholder = st.empty()
                    progress_text_placeholder = st.empty()
                    current_line_placeholder = st.empty()

                    # Handle START
                    if start_job:
                        st.session_state.gcode_job_status = 'running'

                        # Connect to GRBL
                        ser, connect_msg = connect_to_grbl(
                            selected_port, baud_rate)

                        if ser:
                            status_container.info(
                                f"🔗 Connected: {connect_msg}")

                            # Create sender
                            sender = GCodeSender(ser, gcode)

                            # Progress display
                            progress_bar_placeholder.progress(0)

                            # Send G-code line by line
                            while sender.status not in [GCodeSender.STATUS_COMPLETED,
                                                        GCodeSender.STATUS_STOPPED,
                                                        GCodeSender.STATUS_ERROR]:

                                # Check for pause/stop from session state
                                # Note: In Streamlit, this won't update in real-time
                                # but works for the basic flow

                                # Execute one step
                                has_more = sender.run_step()

                                # Update progress display
                                progress = sender.get_progress()

                                progress_bar_placeholder.progress(
                                    progress['percent'] / 100)
                                progress_text_placeholder.markdown(
                                    f"**Progress:** {progress['current_line']} / {progress['total_lines']} lines "
                                    f"({progress['percent']:.1f}%) | "
                                    f"**Sent:** {progress['sent_count']} | "
                                    f"**Errors:** {progress['error_count']}"
                                )

                                # Show current line
                                if progress['current_text']:
                                    current_line_placeholder.code(
                                        f"Line {progress['current_line']}: {progress['current_text']}",
                                        language=None
                                    )

                                if not has_more:
                                    break

                            # Final status
                            final_progress = sender.get_progress()

                            close_grbl_connection(ser)

                            st.session_state.gcode_job_status = final_progress['status']
                            st.session_state.gcode_job_progress = final_progress

                            if final_progress['status'] == GCodeSender.STATUS_COMPLETED:
                                if final_progress['error_count'] == 0:
                                    st.success(
                                        f"✅ Job completed successfully! Sent {final_progress['sent_count']} commands.")
                                    st.balloons()
                                else:
                                    st.warning(
                                        f"⚠️ Job completed with {final_progress['error_count']} errors.")
                                    with st.expander("View errors"):
                                        for err in final_progress['errors']:
                                            st.text(err)
                            elif final_progress['status'] == GCodeSender.STATUS_STOPPED:
                                st.info("⏹️ Job was stopped by user.")
                            else:
                                st.error(
                                    f"❌ Job ended with status: {final_progress['status']}")
                        else:
                            st.error(f"❌ Connection failed: {connect_msg}")
                            st.session_state.gcode_job_status = 'error'

                    # Handle PAUSE (send feed hold to GRBL)
                    if pause_job:
                        try:
                            ser, _ = connect_to_grbl(selected_port, baud_rate)
                            if ser:
                                ser.write(b'!')  # Feed hold
                                st.session_state.gcode_job_status = 'paused'
                                st.info("⏸️ Feed hold sent - Machine paused")
                                close_grbl_connection(ser)
                        except Exception as e:
                            st.error(f"Error pausing: {e}")

                    # Handle RESUME (send cycle start to GRBL)
                    if resume_job:
                        try:
                            ser, _ = connect_to_grbl(selected_port, baud_rate)
                            if ser:
                                ser.write(b'~')  # Cycle start
                                st.session_state.gcode_job_status = 'running'
                                st.info("▶️ Cycle start sent - Machine resumed")
                                close_grbl_connection(ser)
                        except Exception as e:
                            st.error(f"Error resuming: {e}")

                    # Handle STOP (send soft reset to GRBL)
                    if stop_job:
                        try:
                            ser, _ = connect_to_grbl(selected_port, baud_rate)
                            if ser:
                                ser.write(b'\x18')  # Soft reset (Ctrl+X)
                                st.session_state.gcode_job_status = 'stopped'
                                st.warning(
                                    "⏹️ Soft reset sent - Machine stopped")
                                close_grbl_connection(ser)
                        except Exception as e:
                            st.error(f"Error stopping: {e}")

                    # Show current job status
                    st.markdown("---")
                    status_icon = status_colors.get(
                        st.session_state.gcode_job_status, '⚪')
                    st.markdown(
                        f"**Current Status:** {status_icon} {st.session_state.gcode_job_status.upper()}")

                    # Quick commands section
                    st.markdown("---")
                    st.markdown("##### 🎮 Quick Commands")
                    quick_col1, quick_col2, quick_col3, quick_col4 = st.columns(
                        4)

                    with quick_col1:
                        if st.button("🏠 Home ($H)", use_container_width=True):
                            ser, _ = connect_to_grbl(selected_port, baud_rate)
                            if ser:
                                success, resp = send_grbl_command(ser, "$H")
                                st.info(f"Home command: {resp}")
                                close_grbl_connection(ser)

                    with quick_col2:
                        if st.button("🔓 Unlock ($X)", use_container_width=True):
                            ser, _ = connect_to_grbl(selected_port, baud_rate)
                            if ser:
                                success, resp = send_grbl_command(ser, "$X")
                                st.info(f"Unlock: {resp}")
                                close_grbl_connection(ser)

                    with quick_col3:
                        if st.button("📍 Go to Origin", use_container_width=True):
                            ser, _ = connect_to_grbl(selected_port, baud_rate)
                            if ser:
                                send_grbl_command(ser, "G0 X0 Y0")
                                st.info("Moving to origin...")
                                close_grbl_connection(ser)

                    with quick_col4:
                        if st.button("⬆️ Raise Z (+10)", use_container_width=True):
                            ser, _ = connect_to_grbl(selected_port, baud_rate)
                            if ser:
                                send_grbl_command(ser, "G91")  # Relative mode
                                send_grbl_command(ser, "G0 Z10")
                                # Back to absolute
                                send_grbl_command(ser, "G90")
                                st.info("Raised Z by 10mm")
                                close_grbl_connection(ser)

else:
    # Show placeholder when no file is uploaded
    st.markdown(
        """
        <div style="
            background: #356a70;
            border-radius: 20px;
            padding: 3rem 2rem;
            text-align: center;
            margin: 2rem 0;
            box-shadow: inset 4px 4px 8px #264d52, inset -4px -4px 8px #458085;
        ">
            <p style="font-size: 3rem; margin: 0;">📤</p>
            <p style="color: #A8C8CB; margin-top: 1rem; font-family: 'Inter', sans-serif;">
                Drag and drop your design file here<br>
                <small style="color: #7BA8AC;">or click to browse</small>
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

# ============================================================
# CAMERA MONITORING SECTION
# Live view from USB camera to monitor CNC operation
# ============================================================
st.markdown("---")
st.markdown("### 📹 Camera Monitor")
st.caption("Connect a USB camera to monitor your CNC machine during operation.")

# Camera controls in sidebar-style columns
cam_col1, cam_col2 = st.columns([1, 3])

with cam_col1:
    # Find available cameras
    if st.button("🔍 Scan Cameras", use_container_width=True):
        with st.spinner("Scanning for cameras..."):
            cameras = list_available_cameras()
            st.session_state['available_cameras'] = cameras
            if cameras:
                st.success(f"Found {len(cameras)} camera(s)")
            else:
                st.warning("No cameras found")

    # Get available cameras from session state
    available_cameras = st.session_state.get('available_cameras', [])

    if available_cameras:
        selected_camera = st.selectbox(
            "Select Camera",
            available_cameras,
            format_func=lambda x: f"Camera {x}",
            key="camera_select"
        )

        # Get camera info
        cam_info = get_camera_info(selected_camera)
        if cam_info:
            st.caption(f"📐 {cam_info['width']}x{cam_info['height']}")
    else:
        selected_camera = 0
        st.caption("Click 'Scan Cameras' to find available cameras")

with cam_col2:
    # Initialize camera state
    if 'camera_streaming' not in st.session_state:
        st.session_state.camera_streaming = False

    # Camera control buttons
    cam_btn_col1, cam_btn_col2, cam_btn_col3 = st.columns(3)

    with cam_btn_col1:
        start_camera = st.button(
            "▶️ Start Stream",
            use_container_width=True,
            disabled=st.session_state.camera_streaming
        )

    with cam_btn_col2:
        stop_camera = st.button(
            "⏹️ Stop Stream",
            use_container_width=True,
            disabled=not st.session_state.camera_streaming
        )

    with cam_btn_col3:
        take_snapshot = st.button(
            "📸 Snapshot",
            use_container_width=True
        )

# Camera display area
camera_placeholder = st.empty()
camera_status = st.empty()

# Handle snapshot
if take_snapshot:
    with st.spinner("Capturing..."):
        frame = capture_single_frame(selected_camera)
        if frame is not None:
            camera_placeholder.image(
                frame, caption="📸 Snapshot", use_container_width=True)
            camera_status.success("✅ Snapshot captured!")

            # Offer download
            # Convert to PIL Image for download
            img_pil = Image.fromarray(frame)
            buf = io.BytesIO()
            img_pil.save(buf, format='PNG')
            st.download_button(
                "💾 Download Snapshot",
                buf.getvalue(),
                file_name="cnc_snapshot.png",
                mime="image/png"
            )
        else:
            camera_status.error(
                "❌ Failed to capture snapshot. Is the camera connected?")

# Handle streaming
if start_camera:
    st.session_state.camera_streaming = True

if stop_camera:
    st.session_state.camera_streaming = False

# Live stream display
if st.session_state.camera_streaming:
    camera_status.info("🔴 LIVE - Streaming from camera...")

    # Create the camera stream
    stream = CameraStream(selected_camera)

    if stream.start():
        # Streaming loop
        # Note: This runs until the user interacts with another widget
        # which causes Streamlit to rerun the script

        frame_counter = st.empty()

        try:
            while st.session_state.camera_streaming:
                frame_rgb = stream.get_frame_rgb()

                if frame_rgb is not None:
                    # Display the frame
                    camera_placeholder.image(
                        frame_rgb,
                        caption=f"🔴 LIVE | Frame {stream.frame_count}",
                        use_container_width=True
                    )

                    # Small delay to control frame rate
                    # Adjust this value: lower = faster, higher = slower
                    time.sleep(0.033)  # ~30 FPS
                else:
                    camera_status.warning("⚠️ Failed to read frame")
                    break

        except Exception as e:
            camera_status.error(f"❌ Camera error: {e}")
        finally:
            stream.stop()
            camera_status.info("⏹️ Stream stopped")
    else:
        camera_status.error(f"❌ Failed to open camera {selected_camera}")
        st.session_state.camera_streaming = False

# ============================================================
# WORKPIECE ALIGNMENT CHECK UI
# ============================================================
st.markdown("---")
st.markdown('<a name="workpiece-alignment-check"></a>', unsafe_allow_html=True)
st.markdown("#### 🎯 Workpiece Alignment Check")
st.caption("Verify your workpiece is positioned correctly before cutting.")

# Initialize alignment settings in session state
if 'reference_rect' not in st.session_state:
    # Default reference rectangle (center of 640x480 frame)
    st.session_state.reference_rect = (220, 140, 200, 200)

if 'pixels_per_mm' not in st.session_state:
    st.session_state.pixels_per_mm = DEFAULT_PIXELS_PER_MM

if 'alignment_tolerance' not in st.session_state:
    st.session_state.alignment_tolerance = DEFAULT_ALIGNMENT_TOLERANCE_PX

# Settings expander
with st.expander("⚙️ Alignment Settings", expanded=False):
    st.markdown("**Reference Rectangle** (expected workpiece position)")
    st.caption("Define where the workpiece SHOULD be in the camera view")

    ref_col1, ref_col2, ref_col3, ref_col4 = st.columns(4)

    with ref_col1:
        ref_x = st.number_input("X (left edge)", 0, 640,
                                st.session_state.reference_rect[0], key="ref_x")
    with ref_col2:
        ref_y = st.number_input("Y (top edge)", 0, 480,
                                st.session_state.reference_rect[1], key="ref_y")
    with ref_col3:
        ref_w = st.number_input("Width", 10, 640,
                                st.session_state.reference_rect[2], key="ref_w")
    with ref_col4:
        ref_h = st.number_input("Height", 10, 480,
                                st.session_state.reference_rect[3], key="ref_h")

    st.session_state.reference_rect = (ref_x, ref_y, ref_w, ref_h)

    st.markdown("---")
    st.markdown("**Calibration**")

    cal_col1, cal_col2 = st.columns(2)

    with cal_col1:
        st.session_state.pixels_per_mm = st.number_input(
            "Pixels per mm",
            1.0, 100.0,
            st.session_state.pixels_per_mm,
            0.5,
            help="How many pixels equal 1mm. Measure by placing a ruler in view."
        )

    with cal_col2:
        st.session_state.alignment_tolerance = st.number_input(
            "Tolerance (pixels)",
            5, 100,
            int(st.session_state.alignment_tolerance),
            5,
            help="Maximum offset before showing a warning"
        )

    st.markdown("---")
    st.markdown("**Detection Method**")

    detection_method = st.radio(
        "How to detect workpiece",
        ["Edge detection (works for most materials)",
         "Color threshold (for specific colors)"],
        key="detection_method"
    )

    use_color = "Color" in detection_method

    if use_color:
        st.markdown("Set color range for your workpiece:")
        color_col1, color_col2 = st.columns(2)

        with color_col1:
            color_lower = st.color_picker("Lower color bound", "#000000")
            # Convert hex to RGB
            lower_rgb = tuple(int(color_lower.lstrip(
                '#')[i:i+2], 16) for i in (0, 2, 4))

        with color_col2:
            color_upper = st.color_picker("Upper color bound", "#646464")
            upper_rgb = tuple(int(color_upper.lstrip(
                '#')[i:i+2], 16) for i in (0, 2, 4))
    else:
        lower_rgb = (0, 0, 0)
        upper_rgb = (100, 100, 100)

# Alignment check buttons
align_col1, align_col2, align_col3 = st.columns(3)

with align_col1:
    check_alignment_btn = st.button(
        "🎯 Check Alignment", use_container_width=True)

with align_col2:
    set_reference_btn = st.button("📍 Set Current as Reference", use_container_width=True,
                                  help="Use the currently detected workpiece as the reference position")

with align_col3:
    show_guide_btn = st.button(
        "📐 Show Reference Guide", use_container_width=True)

# Alignment results display
alignment_image_placeholder = st.empty()
alignment_status_placeholder = st.empty()
alignment_details_placeholder = st.empty()

# Handle "Check Alignment"
if check_alignment_btn:
    with st.spinner("Capturing and analyzing..."):
        # Capture frame
        frame = capture_single_frame(selected_camera)

        if frame is not None:
            # Detect workpiece
            detected = detect_workpiece_contour(
                frame,
                min_area=500,
                use_color_threshold=use_color,
                color_lower=lower_rgb,
                color_upper=upper_rgb
            )

            # Check alignment
            alignment = check_alignment(
                detected,
                st.session_state.reference_rect,
                tolerance_px=st.session_state.alignment_tolerance,
                pixels_per_mm=st.session_state.pixels_per_mm
            )

            # Draw overlay
            overlay_frame = draw_alignment_overlay(
                frame,
                st.session_state.reference_rect,
                detected,
                alignment
            )

            # Display result
            alignment_image_placeholder.image(
                overlay_frame,
                caption="Alignment Check Result",
                use_container_width=True
            )

            # Show status and AI explanation
            if alignment['aligned']:
                alignment_status_placeholder.success(alignment['suggestion'])
                # Store alignment status for G-code send check
                st.session_state['alignment_ok'] = True
            else:
                alignment_status_placeholder.warning(alignment['suggestion'])
                st.session_state['alignment_ok'] = False

                # Get AI explanation for misalignment
                with st.spinner("🤖 Getting AI assistant's advice..."):
                    # Get selected material if available
                    material = st.session_state.get(
                        'selected_material', 'wood')
                    ai_explanation = get_ai_alignment_explanation(
                        alignment, material)

                # Display AI explanation in a prominent box
                st.markdown("""
                <div style="
                    background: #356a70;
                    border-left: 4px solid #F59E0B;
                    border-radius: 12px;
                    padding: 1.25rem;
                    margin: 1rem 0;
                    box-shadow: 4px 4px 8px #264d52, -4px -4px 8px #458085;
                ">
                    <p style="background: linear-gradient(135deg, #F59E0B, #D97706); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-weight: 700; margin: 0; font-size: 1rem;">
                        🤖 AI Assistant's Advice:
                    </p>
                </div>
                """, unsafe_allow_html=True)

                st.info(ai_explanation)

                # Add quick action buttons
                st.markdown("**Quick Actions:**")
                action_col1, action_col2 = st.columns(2)
                with action_col1:
                    if st.button("🔄 Re-check After Adjustment", key="recheck_btn"):
                        st.rerun()
                with action_col2:
                    if st.button("⚠️ Proceed Anyway (Not Recommended)", key="proceed_anyway"):
                        st.session_state['alignment_ok'] = True
                        st.warning(
                            "⚠️ Proceeding despite misalignment. Be careful!")

            # Show details
            if detected['found']:
                details_md = f"""
                **Alignment Details:**
                | Measurement | Pixels | Millimeters |
                |-------------|--------|-------------|
                | X Offset | {alignment['offset_x_px']:.0f} px | {alignment['offset_x_mm']:.1f} mm |
                | Y Offset | {alignment['offset_y_px']:.0f} px | {alignment['offset_y_mm']:.1f} mm |
                | Total Offset | {alignment['total_offset_px']:.0f} px | {alignment['total_offset_mm']:.1f} mm |
                | Tolerance | {st.session_state.alignment_tolerance} px | {st.session_state.alignment_tolerance / st.session_state.pixels_per_mm:.1f} mm |
                """
                alignment_details_placeholder.markdown(details_md)
            else:
                alignment_details_placeholder.error(
                    "No workpiece detected. Make sure the workpiece is visible in the camera view.")
                st.session_state['alignment_ok'] = False
        else:
            alignment_status_placeholder.error(
                "❌ Failed to capture frame. Is the camera connected?")
            st.session_state['alignment_ok'] = False

# Handle "Set Current as Reference"
if set_reference_btn:
    with st.spinner("Detecting workpiece..."):
        frame = capture_single_frame(selected_camera)

        if frame is not None:
            detected = detect_workpiece_contour(
                frame,
                min_area=500,
                use_color_threshold=use_color,
                color_lower=lower_rgb,
                color_upper=upper_rgb
            )

            if detected['found']:
                # Set the detected bounding box as the new reference
                st.session_state.reference_rect = detected['bounding_box']
                alignment_status_placeholder.success(
                    f"✅ Reference set to: X={detected['bounding_box'][0]}, "
                    f"Y={detected['bounding_box'][1]}, "
                    f"W={detected['bounding_box'][2]}, "
                    f"H={detected['bounding_box'][3]}"
                )

                # Show the captured frame with the new reference
                overlay = draw_alignment_overlay(
                    frame,
                    st.session_state.reference_rect,
                    detected,
                    {'aligned': True, 'suggestion': 'Reference set!'}
                )
                alignment_image_placeholder.image(overlay, caption="New Reference Position",
                                                  use_container_width=True)
            else:
                alignment_status_placeholder.error(
                    "❌ No workpiece detected. Cannot set reference.")
        else:
            alignment_status_placeholder.error("❌ Failed to capture frame.")

# Handle "Show Reference Guide"
if show_guide_btn:
    frame = capture_single_frame(selected_camera)

    if frame is not None:
        # Draw just the reference rectangle on the frame
        overlay = frame.copy()
        ref_x, ref_y, ref_w, ref_h = st.session_state.reference_rect

        # Draw reference rectangle
        cv2.rectangle(overlay, (ref_x, ref_y), (ref_x + ref_w, ref_y + ref_h),
                      (0, 255, 0), 3)

        # Draw center crosshair
        center_x = ref_x + ref_w // 2
        center_y = ref_y + ref_h // 2
        cv2.line(overlay, (center_x - 20, center_y),
                 (center_x + 20, center_y), (0, 255, 0), 2)
        cv2.line(overlay, (center_x, center_y - 20),
                 (center_x, center_y + 20), (0, 255, 0), 2)

        # Add text
        cv2.putText(overlay, "Place workpiece here", (ref_x, ref_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        alignment_image_placeholder.image(overlay, caption="Reference Position Guide",
                                          use_container_width=True)
        alignment_status_placeholder.info(
            "📐 Position your workpiece within the green rectangle")
    else:
        alignment_status_placeholder.error("❌ Failed to capture frame.")

# Alignment how-it-works expander
with st.expander("📖 How alignment check works"):
    st.markdown("""
    ### How the Alignment Check Works
    
    ```
    ┌─────────────────────────────────────────────────────────────────┐
    │                  ALIGNMENT CHECK PROCESS                        │
    │                                                                 │
    │  1. CAPTURE FRAME                                               │
    │     Camera takes a picture of the work area                     │
    │                                                                 │
    │  2. DETECT WORKPIECE                                            │
    │     ┌─────────────────────────────────┐                         │
    │     │   Edge Detection (Canny)        │                         │
    │     │   • Convert to grayscale        │                         │
    │     │   • Apply blur to reduce noise  │                         │
    │     │   • Find edges (brightness      │                         │
    │     │     changes)                    │                         │
    │     │   • Find contours (outlines)    │                         │
    │     │   • Get bounding rectangle      │                         │
    │     └─────────────────────────────────┘                         │
    │                                                                 │
    │  3. COMPARE TO REFERENCE                                        │
    │     ┌─────────────────────────────────┐                         │
    │     │         CAMERA VIEW             │                         │
    │     │    ┌─────────┐                  │                         │
    │     │    │ REF ●   │ ← Reference      │                         │
    │     │    │ (green) │   (expected)     │                         │
    │     │    └─────────┘                  │                         │
    │     │        ↕ offset                 │                         │
    │     │    ┌─────────┐                  │                         │
    │     │    │ DET ●   │ ← Detected       │                         │
    │     │    │ (blue)  │   (actual)       │                         │
    │     │    └─────────┘                  │                         │
    │     └─────────────────────────────────┘                         │
    │                                                                 │
    │  4. CALCULATE OFFSET                                            │
    │     • X offset = Detected X - Reference X                       │
    │     • Y offset = Detected Y - Reference Y                       │
    │     • Convert pixels to mm using calibration                    │
    │                                                                 │
    │  5. GENERATE SUGGESTION                                         │
    │     If offset > tolerance:                                      │
    │       "Move stock 3.2 mm to the LEFT and 1.5 mm UP"            │
    └─────────────────────────────────────────────────────────────────┘
    ```
    
    ### Calibration Tips
    
    1. **Measure pixels per mm:**
       - Place a ruler in the camera view
       - Count how many pixels = 10mm
       - Divide by 10 to get pixels/mm
    
    2. **Set the reference:**
       - Position workpiece exactly where you want it
       - Click "Set Current as Reference"
       - This saves the position for future checks
    
    3. **Tolerance setting:**
       - Lower = more strict (warns for small offsets)
       - Higher = more lenient (only warns for large offsets)
       - Start with 20 pixels (~2mm) and adjust
    """)

# Camera explanation expander
with st.expander("📖 How the camera works"):
    st.markdown("""
    ### How USB Camera Streaming Works
    
    ```
    ┌─────────────────────────────────────────────────────────────┐
    │                    CAMERA LOOP                              │
    │                                                             │
    │  1. OPEN CAMERA                                             │
    │     cap = cv2.VideoCapture(0)                               │
    │     └─► Opens camera at index 0 (first USB camera)          │
    │                                                             │
    │  2. READ FRAME                                              │
    │     ret, frame = cap.read()                                 │
    │     └─► ret = True/False (success)                          │
    │     └─► frame = Image data (640x480 pixels, 3 colors)       │
    │                                                             │
    │  3. CONVERT COLORS                                          │
    │     frame_rgb = cv2.cvtColor(frame, BGR2RGB)                │
    │     └─► OpenCV uses BGR, Streamlit needs RGB                │
    │                                                             │
    │  4. DISPLAY                                                 │
    │     st.image(frame_rgb)                                     │
    │     └─► Shows the frame in the browser                      │
    │                                                             │
    │  5. REPEAT (loop back to step 2)                            │
    │     time.sleep(0.033)  # ~30 frames per second              │
    │                                                             │
    │  6. CLEANUP                                                 │
    │     cap.release()                                           │
    │     └─► Free the camera when done                           │
    └─────────────────────────────────────────────────────────────┘
    ```
    
    **What is a frame?**
    - A single image captured from the camera
    - Typically 640x480 or 1280x720 pixels
    - Each pixel has 3 values: Red, Green, Blue (0-255)
    - Video is just many frames shown quickly (30+ per second)
    
    **Why convert BGR to RGB?**
    - OpenCV uses BGR (Blue-Green-Red) color order
    - Most other software uses RGB (Red-Green-Blue)
    - Without conversion, reds look blue and blues look red!
    """)

# ============================================================
# FOOTER - Neumorphic Design
# ============================================================
st.markdown(
    """
    <div style="text-align: center; padding: 2rem; margin-top: 2rem; background: #356a70; border-radius: 20px; box-shadow: 6px 6px 12px #264d52, -6px -6px 12px #458085;">
        <p style="color: #E8F4F5; font-size: 0.95rem; margin-bottom: 0.5rem; font-family: 'Inter', sans-serif;">
            <span style="background: linear-gradient(135deg, #00D4FF 0%, #7C3AED 50%, #9B59FF 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-weight: 700;">InnovateAI</span> CAM System
        </p>
        <p style="color: #A8C8CB; font-size: 0.85rem; font-family: 'Inter', sans-serif;">
            Built for 3018 Pro Ultra CNC • Precision Manufacturing Made Simple
        </p>
        <div style="display: flex; justify-content: center; gap: 0.75rem; margin-top: 1.25rem;">
            <div style="width: 10px; height: 10px; background: linear-gradient(135deg, #00D4FF, #00B4D8); border-radius: 50%; box-shadow: 2px 2px 4px #264d52, -2px -2px 4px #458085;"></div>
            <div style="width: 10px; height: 10px; background: linear-gradient(135deg, #7C3AED, #9B59FF); border-radius: 50%; box-shadow: 2px 2px 4px #264d52, -2px -2px 4px #458085;"></div>
            <div style="width: 10px; height: 10px; background: linear-gradient(135deg, #10B981, #059669); border-radius: 50%; box-shadow: 2px 2px 4px #264d52, -2px -2px 4px #458085;"></div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)
