"""
Indian Sign Language Recognition - real-time, rule-based gesture detection.

  * Words (Mode 1), numbers (Mode 2) and alphabets (Mode 3), detected from
    MediaPipe Holistic landmarks - no ML model needed.
  * Every recognition is shown in English and in Bengali.
  * Always uses the attached external / USB camera; the built-in laptop
    camera is never opened.
  * A 3-second buffer runs before recognition starts and after each result.

Run:
    $env:PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="python"; python realtime-detection.py

Useful environment variables:
    ISL_CAMERA_NAME            pick a camera by name fragment, e.g. "ZEB"
    ISL_CAMERA_INDEX           pick a camera by index
    ISL_ALLOW_BUILTIN_CAMERA   set to 1 to permit the laptop camera
    ISL_BENGALI_FONT           path to a Bengali .ttf/.ttc font
    python realtime-detection.py --list-cameras   show the detected cameras
"""

import os
import sys

# Bengali is printed to the console as well as drawn on screen, so make sure
# stdout can carry it - a redirected or legacy code page console would
# otherwise raise UnicodeEncodeError halfway through a run.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ------------------------------------------------------------------
#  Project environment bootstrap
#  The gesture detectors use MediaPipe's legacy "solutions" API
#  (Holistic), which exists only in mediapipe <= 0.10.21, so the project
#  keeps its dependencies pinned in its own .venv. If the script is
#  started with a different interpreter, it re-runs itself with .venv's
#  python so plain "python realtime-detection.py" always works.
#  Set ISL_NO_BOOTSTRAP=1 to disable this.
# ------------------------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

SETUP_HELP = """
  Create the project environment once:

      python -m venv .venv
      .\\.venv\\Scripts\\python -m pip install -r requirements-local.txt

  Then run the app the usual way; it picks up .venv automatically.
"""


def _project_venv_python():
    """Path to the project venv interpreter, or None when there is no venv."""
    for parts in (("Scripts", "python.exe"), ("bin", "python")):
        candidate = os.path.join(PROJECT_ROOT, ".venv", *parts)
        if os.path.exists(candidate):
            return candidate
    return None


def _bootstrap():
    """Re-run this script with the project venv interpreter when needed."""
    if os.environ.get("ISL_NO_BOOTSTRAP"):
        return
    venv_python = _project_venv_python()
    if venv_python is None:
        return
    if os.path.normcase(os.path.abspath(venv_python)) == os.path.normcase(sys.executable):
        return

    import subprocess
    env = dict(os.environ)
    env["ISL_NO_BOOTSTRAP"] = "1"
    env.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
    print(f"[SETUP] Using the project environment: {venv_python}", flush=True)
    command = [venv_python, os.path.abspath(__file__)] + sys.argv[1:]
    raise SystemExit(subprocess.call(command, env=env))


_bootstrap()


import cv2
import numpy as np
import io
import json
import time
import queue
import threading
import mediapipe as mp
from collections import deque

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None

# MediaPipe setup - the legacy "solutions" API is required (mediapipe <= 0.10.21)
if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "holistic"):
    print(f"\nERROR: this MediaPipe build ({getattr(mp, '__version__', 'unknown')}) does not "
          "provide the legacy 'solutions' API (Holistic) that this script needs.")
    print(SETUP_HELP)
    raise SystemExit(1)

mp_drawing = mp.solutions.drawing_utils
mp_holistic = mp.solutions.holistic
mp_drawing_styles = mp.solutions.drawing_styles

# Title of the live recognition window.
WINDOW_TITLE = 'ISL Recognition  -  English + Bangla'

if os.name == "nt":
    # Let the console show the Bengali output instead of mojibake.
    try:
        import ctypes
        ctypes.windll.kernel32.SetConsoleOutputCP(65001)
    except Exception:
        pass


def screen_size():
    """Usable screen size in pixels (falls back to 1920x1080)."""
    if os.name == "nt":
        try:
            import ctypes
            user32 = ctypes.windll.user32
            return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
        except Exception:
            pass
    return 1920, 1080


def _restore_window(title):
    """Take the window out of a maximised state so its size can be set."""
    if os.name != "nt":
        return
    try:
        import ctypes
        hwnd = ctypes.windll.user32.FindWindowW(None, title)
        if hwnd:
            ctypes.windll.user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    except Exception:
        pass


def dpi_factor():
    """Display scaling factor: 1.25 on a 125% display, 1.0 on an unscaled one."""
    if os.name != "nt":
        return 1.0
    try:
        import ctypes
        # GetDpiForSystem() reports 96 to a DPI-unaware process, so compare the
        # physical desktop width with the logical one instead.
        hdc = ctypes.windll.user32.GetDC(0)
        try:
            physical = ctypes.windll.gdi32.GetDeviceCaps(hdc, 118)  # DESKTOPHORZRES
            logical = ctypes.windll.gdi32.GetDeviceCaps(hdc, 8)     # HORZRES
        finally:
            ctypes.windll.user32.ReleaseDC(0, hdc)
        if logical > 0 and physical > 0:
            return max(1.0, physical / float(logical))
    except Exception:
        pass
    return 1.0


def display_scale(frame_w=1280, frame_h=720):
    """
    How much a frame must shrink before it is shown.

    On a scaled display OpenCV sizes the window from the image in logical
    pixels but paints it in physical pixels, so the picture ends up
    display-scaling times too large for its own window and the right edge
    (mode banner) and bottom (caption) get cropped. Shrinking the frame by
    that same factor makes the two match exactly.
    """
    screen_w, screen_h = screen_size()
    fit = min(1.0, (screen_w - 60) / float(frame_w), (screen_h - 140) / float(frame_h))
    return fit / dpi_factor()


def create_fitted_window(title):
    """
    Create the display window. AUTOSIZE shows the frame pixel for pixel:
    a resizable window kept being maximised by Windows, and OpenCV then
    cropped the frame - which cut off the mode banner on the right and the
    bilingual caption at the bottom.
    """
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    _restore_window(title)
    cv2.moveWindow(title, 20, 20)
    return title


def show_frame(title, frame):
    """Show a frame, shrinking it first only if the screen is too small."""
    h, w = frame.shape[:2]
    scale = display_scale(w, h)
    if scale < 0.995:
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_AREA)
    cv2.imshow(title, frame)


# ============================================================
#  EXTERNAL CAMERA SELECTION
#  The attached USB / external camera is always used.
#  The built-in laptop camera is never opened.
# ============================================================

CAM_WIDTH = 1280
CAM_HEIGHT = 720

# Device-name fragments that identify a built-in / internal laptop camera.
# A device whose name matches any of these is never opened.
BUILTIN_CAMERA_HINTS = (
    "integrated", "built-in", "builtin", "internal",
    "truevision", "tru vision", "hp wide vision", "hp hd camera",
    "laptop", "notebook", "easycamera", "ir camera", "infrared",
    "windows hello", "user facing", "front camera",
)

# Software / virtual cameras: usable, but only as a last resort.
VIRTUAL_CAMERA_HINTS = (
    "obs", "virtual", "vcam", "manycam", "xsplit", "snap camera",
    "nvidia broadcast", "screen capture", "unity video capture",
    "splitcam",
)


def _env_flag(name, default=False):
    """Read a boolean environment variable."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def list_camera_devices():
    """
    Return [(index, name), ...] for the connected video capture devices, in the
    same order OpenCV's DirectShow backend indexes them.
    Returns [] when the device names cannot be read (pygrabber unavailable).
    """
    try:
        from pygrabber.dshow_graph import FilterGraph
    except Exception:
        return []
    try:
        return list(enumerate(FilterGraph().get_input_devices()))
    except Exception as e:
        print(f"[CAMERA] Could not enumerate device names: {e}")
        return []


def classify_camera(name):
    """Classify a camera device name as 'builtin', 'virtual' or 'external'."""
    low = (name or "").lower()
    if any(hint in low for hint in BUILTIN_CAMERA_HINTS):
        return "builtin"
    if any(hint in low for hint in VIRTUAL_CAMERA_HINTS):
        return "virtual"
    return "external"


def _open_with_backend(index, backend):
    """Open one camera index with one backend and prove it delivers frames."""
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    # USB cameras often need a few reads before the first real frame arrives.
    for _ in range(12):
        ret, frame = cap.read()
        if ret and frame is not None and frame.size:
            return cap
        time.sleep(0.05)

    cap.release()
    return None


def open_camera_index(index, name=""):
    """Try to open a camera index, DirectShow first then Media Foundation."""
    for backend, backend_name in ((cv2.CAP_DSHOW, "DSHOW"), (cv2.CAP_MSMF, "MSMF")):
        cap = _open_with_backend(index, backend)
        if cap is not None:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            label = name or f"index {index}"
            print(f"[CAMERA] Using '{label}' (index {index}, {backend_name}) at {w}x{h}")
            return cap
    return None


def open_external_camera():
    """
    Open the external camera and return (cap, name), or (None, None).

    Resolution order:
      1. ISL_CAMERA_INDEX  - explicit index (still refuses the built-in camera)
      2. ISL_CAMERA_NAME   - name fragment, e.g. "ZEB"
      3. first external (not built-in, not virtual) device
      4. virtual cameras (OBS etc.) as a last resort
    The built-in laptop camera is skipped unless ISL_ALLOW_BUILTIN_CAMERA=1.
    """
    allow_builtin = _env_flag("ISL_ALLOW_BUILTIN_CAMERA")
    wanted_name = (os.environ.get("ISL_CAMERA_NAME") or "").strip()
    forced_index = (os.environ.get("ISL_CAMERA_INDEX") or "").strip()

    devices = list_camera_devices()
    names = dict(devices)

    if devices:
        print("[CAMERA] Video devices found:")
        for idx, nm in devices:
            kind = classify_camera(nm)
            skip = (kind == "builtin" and not allow_builtin)
            note = "   <- laptop camera, will not be used" if skip else ""
            print(f"           [{idx}] {nm}  ({kind}){note}")
    else:
        print("[CAMERA] Device names unavailable (install pygrabber for name-based "
              "selection); probing camera indexes instead.")

    if allow_builtin:
        print("[CAMERA] ISL_ALLOW_BUILTIN_CAMERA=1 - the built-in camera is allowed.")

    # --- 1. explicit index override -------------------------------------
    if forced_index:
        try:
            idx = int(forced_index)
        except ValueError:
            print(f"[CAMERA] Ignoring invalid ISL_CAMERA_INDEX={forced_index!r}")
        else:
            if classify_camera(names.get(idx, "")) == "builtin" and not allow_builtin:
                print(f"[CAMERA] ISL_CAMERA_INDEX={idx} is the built-in camera "
                      f"({names.get(idx)}) - refusing it.")
            else:
                cap = open_camera_index(idx, names.get(idx, ""))
                if cap is not None:
                    return cap, names.get(idx, f"index {idx}")
                print(f"[CAMERA] Could not open ISL_CAMERA_INDEX={idx}, continuing search.")

    # --- 2..4. build the candidate list ---------------------------------
    candidates = []

    def add(entry):
        if entry not in candidates:
            candidates.append(entry)

    if devices:
        if wanted_name:
            for idx, nm in devices:
                if wanted_name.lower() in nm.lower():
                    if classify_camera(nm) == "builtin" and not allow_builtin:
                        print(f"[CAMERA] ISL_CAMERA_NAME matches the built-in camera "
                              f"({nm}) - refusing it.")
                        continue
                    add((idx, nm))
        for idx, nm in devices:
            if classify_camera(nm) == "external":
                add((idx, nm))
        for idx, nm in devices:
            if classify_camera(nm) == "virtual":
                add((idx, nm))
        if allow_builtin:
            for idx, nm in devices:
                add((idx, nm))
    else:
        # No names available: index 0 is the built-in camera on virtually every
        # laptop, so probing starts at 1.
        for idx in range(0 if allow_builtin else 1, 8):
            add((idx, ""))

    for idx, nm in candidates:
        cap = open_camera_index(idx, nm)
        if cap is not None:
            return cap, (nm or f"index {idx}")
        label = f" ({nm})" if nm else ""
        print(f"[CAMERA] Index {idx}{label} is not usable, trying the next one.")

    return None, None


def print_camera_report():
    """Print the detected cameras and which one would be used (--list-cameras)."""
    devices = list_camera_devices()
    if not devices:
        print("No device names available (pygrabber is not installed).")
        return
    print("Detected cameras:")
    for idx, nm in devices:
        print(f"  [{idx}] {nm}  ({classify_camera(nm)})")
    chosen = next(((i, n) for i, n in devices if classify_camera(n) == "external"), None)
    if chosen is None:
        chosen = next(((i, n) for i, n in devices if classify_camera(n) == "virtual"), None)
    if chosen is None:
        print("\nNo external camera found - connect your USB camera.")
    else:
        print(f"\nWould use: [{chosen[0]}] {chosen[1]}")


# ============================================================
#  BENGALI OUTPUT  (English + বাংলা shown for every recognition)
# ============================================================

# Mode 1 - word / sentence gestures.  Keys are the English labels produced by
# gesture_map, matched case-insensitively.
BENGALI_WORDS = {
    "Namaste": "নমস্কার",
    "I want to go home": "আমি বাড়ি যেতে চাই",
    "I am Indian": "আমি ভারতীয়",
    "Female": "মহিলা",
    "Sorry": "দুঃখিত",
    "Listen / Hear it": "শোনো",
    "Me": "আমি",
    "Hungry": "আমার খিদে পেয়েছে",
    "Male": "পুরুষ",
    "Thank you": "ধন্যবাদ",
    "Sibling": "ভাইবোন",
    "Welcome": "স্বাগতম",
    "I want Doctor": "আমার ডাক্তার দরকার",
    "i want water": "আমি জল চাই",
    "My name is": "আমার নাম",
    "Blind": "অন্ধ",
    "Strong": "শক্তিশালী",
    "Difficult": "কঠিন",
    "are you okay ?": "তুমি ঠিক আছো?",
    "Okay": "ঠিক আছে",
    "not agree": "আমি একমত নই",
    "Hello": "হ্যালো",
    "Big": "বড়",
    "Yes": "হ্যাঁ",
    "No": "না",
}

# Romanised Bengali, used only if no Bengali font can be rendered.
ROMAN_BENGALI_WORDS = {
    "Namaste": "Nomoskar",
    "I want to go home": "Ami bari jete chai",
    "I am Indian": "Ami Bharatiyo",
    "Female": "Mohila",
    "Sorry": "Dukkhito",
    "Listen / Hear it": "Shono",
    "Me": "Ami",
    "Hungry": "Amar khide peyeche",
    "Male": "Purush",
    "Thank you": "Dhonnobad",
    "Sibling": "Bhai-bon",
    "Welcome": "Swagotom",
    "I want Doctor": "Amar daktar dorkar",
    "i want water": "Ami jol chai",
    "My name is": "Amar naam",
    "Blind": "Ondho",
    "Strong": "Shoktishali",
    "Difficult": "Kothin",
    "are you okay ?": "Tumi thik achho?",
    "Okay": "Thik achhe",
    "not agree": "Ami ekmot noi",
    "Hello": "Hyalo",
    "Big": "Boro",
    "Yes": "Hyan",
    "No": "Na",
}

# Mode 2 - numbers: Bengali numeral + Bengali number word.
BENGALI_NUMERALS = {
    "0": "০", "1": "১", "2": "২", "3": "৩", "4": "৪",
    "5": "৫", "6": "৬", "7": "৭", "8": "৮", "9": "৯",
}
BENGALI_NUMBER_WORDS = {
    "0": "শূন্য", "1": "এক", "2": "দুই", "3": "তিন", "4": "চার",
    "5": "পাঁচ", "6": "ছয়", "7": "সাত", "8": "আট", "9": "নয়",
}
ROMAN_NUMBER_WORDS = {
    "0": "shunno", "1": "ek", "2": "dui", "3": "tin", "4": "char",
    "5": "panch", "6": "chhoy", "7": "sat", "8": "aat", "9": "noy",
}

# Mode 3 - alphabets: nearest Bengali letter for each Latin letter.
BENGALI_LETTERS = {
    "A": "অ", "B": "ব", "C": "চ", "D": "দ", "E": "এ", "F": "ফ",
    "G": "গ", "H": "হ", "I": "ই", "J": "জ", "K": "ক", "L": "ল",
    "M": "ম", "N": "ন", "O": "ও", "P": "প", "Q": "ক", "R": "র",
    "S": "স", "T": "ত", "U": "উ", "V": "ভ", "W": "ও", "X": "ক্স",
    "Y": "য়", "Z": "জ",
}
ROMAN_LETTERS = {
    "A": "o", "B": "bo", "C": "cho", "D": "do", "E": "e", "F": "pho",
    "G": "go", "H": "ho", "I": "i", "J": "jo", "K": "ko", "L": "lo",
    "M": "mo", "N": "no", "O": "o", "P": "po", "Q": "ko", "R": "ro",
    "S": "so", "T": "to", "U": "u", "V": "bho", "W": "o", "X": "kso",
    "Y": "yo", "Z": "jo",
}

_BENGALI_WORDS_CI = {k.strip().lower(): v for k, v in BENGALI_WORDS.items()}
_ROMAN_WORDS_CI = {k.strip().lower(): v for k, v in ROMAN_BENGALI_WORDS.items()}


def bengali_for(label):
    """Bengali text for a recognised English label ('' when unknown)."""
    if not label:
        return ""
    key = " ".join(str(label).split())
    hit = _BENGALI_WORDS_CI.get(key.lower())
    if hit:
        return hit
    if key in BENGALI_NUMERALS:
        return f"{BENGALI_NUMERALS[key]}  ({BENGALI_NUMBER_WORDS[key]})"
    if len(key) == 1 and key.upper() in BENGALI_LETTERS:
        return BENGALI_LETTERS[key.upper()]
    return ""


def roman_bengali_for(label):
    """Romanised Bengali for a recognised English label ('' when unknown)."""
    if not label:
        return ""
    key = " ".join(str(label).split())
    hit = _ROMAN_WORDS_CI.get(key.lower())
    if hit:
        return hit
    if key in ROMAN_NUMBER_WORDS:
        return f"{key} ({ROMAN_NUMBER_WORDS[key]})"
    if len(key) == 1 and key.upper() in ROMAN_LETTERS:
        return ROMAN_LETTERS[key.upper()]
    return ""


def bengali_speech_for(label):
    """
    Bengali text to *speak* for a label. Numbers are spoken as the word only
    ("পাঁচ"), not as the numeral plus its word as shown on screen.
    """
    if not label:
        return ""
    key = " ".join(str(label).split())
    if key in BENGALI_NUMBER_WORDS:
        return BENGALI_NUMBER_WORDS[key]
    return bengali_for(key)


# ============================================================
#  HINDI OUTPUT  (spoken when Hindi is chosen at start-up)
# ============================================================

HINDI_WORDS = {
    "Namaste": "नमस्ते",
    "I want to go home": "मुझे घर जाना है",
    "I am Indian": "मैं भारतीय हूँ",
    "Female": "महिला",
    "Sorry": "माफ़ कीजिए",
    "Listen / Hear it": "सुनो",
    "Me": "मैं",
    "Hungry": "मुझे भूख लगी है",
    "Male": "पुरुष",
    "Thank you": "धन्यवाद",
    "Sibling": "भाई-बहन",
    "Welcome": "स्वागत है",
    "I want Doctor": "मुझे डॉक्टर चाहिए",
    "i want water": "मुझे पानी चाहिए",
    "My name is": "मेरा नाम है",
    "Blind": "अंधा",
    "Strong": "मज़बूत",
    "Difficult": "कठिन",
    "are you okay ?": "क्या तुम ठीक हो?",
    "Okay": "ठीक है",
    "not agree": "मैं सहमत नहीं हूँ",
    "Hello": "हैलो",
    "Big": "बड़ा",
    "Yes": "हाँ",
    "No": "नहीं",
}

HINDI_NUMERALS = {
    "0": "०", "1": "१", "2": "२", "3": "३", "4": "४",
    "5": "५", "6": "६", "7": "७", "8": "८", "9": "९",
}
HINDI_NUMBER_WORDS = {
    "0": "शून्य", "1": "एक", "2": "दो", "3": "तीन", "4": "चार",
    "5": "पाँच", "6": "छह", "7": "सात", "8": "आठ", "9": "नौ",
}

# Nearest Devanagari letter for each Latin letter.
HINDI_LETTERS = {
    "A": "अ", "B": "ब", "C": "च", "D": "द", "E": "ए", "F": "फ",
    "G": "ग", "H": "ह", "I": "इ", "J": "ज", "K": "क", "L": "ल",
    "M": "म", "N": "न", "O": "ओ", "P": "प", "Q": "क़", "R": "र",
    "S": "स", "T": "त", "U": "उ", "V": "व", "W": "व", "X": "क्स",
    "Y": "य", "Z": "ज़",
}

_HINDI_WORDS_CI = {k.strip().lower(): v for k, v in HINDI_WORDS.items()}


def hindi_for(label):
    """Hindi text for a recognised English label ('' when unknown)."""
    if not label:
        return ""
    key = " ".join(str(label).split())
    hit = _HINDI_WORDS_CI.get(key.lower())
    if hit:
        return hit
    if key in HINDI_NUMERALS:
        return f"{HINDI_NUMERALS[key]}  ({HINDI_NUMBER_WORDS[key]})"
    if len(key) == 1 and key.upper() in HINDI_LETTERS:
        return HINDI_LETTERS[key.upper()]
    return ""


def hindi_speech_for(label):
    """Hindi text to *speak*: numbers are spoken as the word only."""
    if not label:
        return ""
    key = " ".join(str(label).split())
    if key in HINDI_NUMBER_WORDS:
        return HINDI_NUMBER_WORDS[key]
    return hindi_for(key)


def translation_for(label, language):
    """Display text for a label in 'bn' or 'hi'."""
    return hindi_for(label) if language == "hi" else bengali_for(label)


def speech_text_for(label, language):
    """Spoken text for a label in 'bn', 'hi' or 'en'."""
    if language == "hi":
        return hindi_speech_for(label)
    if language == "bn":
        return bengali_speech_for(label)
    return label


# ---- Bengali text rendering --------------------------------------------
# OpenCV's putText cannot draw Bengali, so the text is rasterised here and
# alpha-blended onto the frame:
#   tier 1  harfbuzz shaping + freetype rasterising  (correct conjuncts/matras)
#   tier 2  Pillow                                   (no shaping, still legible)
#   tier 3  romanised Bengali through cv2.putText     (always available)

BENGALI_FONT_CANDIDATES = (
    ("C:/Windows/Fonts/Nirmala.ttc", 0),
    ("C:/Windows/Fonts/NirmalaS.ttf", 0),
    ("C:/Windows/Fonts/NirmalaB.ttf", 0),
    ("C:/Windows/Fonts/Shonar.ttf", 0),
    ("C:/Windows/Fonts/vrinda.ttf", 0),
    ("C:/Windows/Fonts/Vrinda.ttf", 0),
    ("C:/Windows/Fonts/NotoSansBengali-Regular.ttf", 0),
    ("C:/Windows/Fonts/kalpurush.ttf", 0),
    (os.path.join(os.path.dirname(os.path.abspath(__file__)),
                  "fonts", "NotoSansBengali-Regular.ttf"), 0),
    ("/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf", 0),
    ("/usr/share/fonts/truetype/lohit-bengali/Lohit-Bengali.ttf", 0),
    ("/System/Library/Fonts/Supplemental/Bangla Sangam MN.ttc", 0),
)

INDIC_TEST_CHARS = (0x0995, 0x0915)  # ক and क - Bengali and Devanagari


class BengaliTextRenderer:
    """Rasterises Bengali text into alpha masks and blends them onto frames."""

    def __init__(self):
        self.engine = None          # 'harfbuzz', 'pillow' or None
        self.font_path = None
        self.font_index = 0
        self._hb_font = None
        self._ft_face = None
        self._pil = None
        self._cache = {}
        self._setup()

    # -- setup ----------------------------------------------------------
    def _font_candidates(self):
        override = (os.environ.get("ISL_BENGALI_FONT") or "").strip()
        if override:
            yield (override, 0)
        for path, idx in BENGALI_FONT_CANDIDATES:
            yield (path, idx)

    def _setup(self):
        for path, idx in self._font_candidates():
            if not path or not os.path.exists(path):
                continue
            if self._setup_harfbuzz(path, idx):
                self.engine = "harfbuzz"
            elif self._setup_pillow(path, idx):
                self.engine = "pillow"
            else:
                continue
            self.font_path, self.font_index = path, idx
            print(f"[BENGALI] Text rendering ready - {os.path.basename(path)} "
                  f"({self.engine} engine)")
            return
        print("[BENGALI] No Bengali font found; showing romanised Bengali instead. "
              "Install 'Nirmala UI' or Noto Sans Bengali for Bengali script.")

    def _setup_harfbuzz(self, path, idx):
        try:
            import uharfbuzz as hb
            import freetype
        except Exception:
            return False
        try:
            ft_face = freetype.Face(path, idx)
            if any(ft_face.get_char_index(c) == 0 for c in INDIC_TEST_CHARS):
                return False
            with open(path, "rb") as fh:
                data = fh.read()
            try:
                hb_face = hb.Face(data, idx)
            except TypeError:
                hb_face = hb.Face(data)
            self._hb = hb
            self._hb_font = hb.Font(hb_face)
            self._ft_face = ft_face
            self._ft_size = None
            self._render_flags = freetype.FT_LOAD_RENDER
            return True
        except Exception as e:
            print(f"[BENGALI] {os.path.basename(path)}: harfbuzz setup failed ({e})")
            return False

    def _setup_pillow(self, path, idx):
        try:
            from PIL import Image, ImageDraw, ImageFont
        except Exception:
            return False
        try:
            ImageFont.truetype(path, 32, index=idx)
        except Exception:
            return False
        self._pil = (Image, ImageDraw, ImageFont)
        return True

    @property
    def available(self):
        return self.engine is not None

    # -- rasterising ----------------------------------------------------
    def _mask_harfbuzz(self, text, size):
        """Shape with harfbuzz, rasterise with freetype. Returns (mask, dx, dy)."""
        hb = self._hb
        self._hb_font.scale = (size * 64, size * 64)
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(self._hb_font, buf)

        if self._ft_size != size:
            self._ft_face.set_pixel_sizes(0, size)
            self._ft_size = size

        pen = 0.0
        glyphs = []
        for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
            self._ft_face.load_glyph(info.codepoint, self._render_flags)
            slot = self._ft_face.glyph
            bitmap = slot.bitmap
            if bitmap.rows and bitmap.width:
                arr = np.array(bitmap.buffer, dtype=np.uint8)
                arr = arr.reshape(bitmap.rows, bitmap.pitch)[:, :bitmap.width]
                gx = pen + pos.x_offset / 64.0 + slot.bitmap_left
                gy = -(pos.y_offset / 64.0) - slot.bitmap_top
                glyphs.append((arr.copy(), gx, gy))
            pen += pos.x_advance / 64.0

        if not glyphs:
            return np.zeros((1, 1), np.uint8), 0, 0

        x0 = min(0.0, min(g[1] for g in glyphs))
        y0 = min(g[2] for g in glyphs)
        x1 = max(pen, max(g[1] + g[0].shape[1] for g in glyphs))
        y1 = max(g[2] + g[0].shape[0] for g in glyphs)

        mask = np.zeros((int(np.ceil(y1 - y0)) + 1, int(np.ceil(x1 - x0)) + 1), np.uint8)
        for arr, gx, gy in glyphs:
            px, py = int(round(gx - x0)), int(round(gy - y0))
            h, w = arr.shape
            region = mask[py:py + h, px:px + w]
            if region.size:
                np.maximum(region, arr[:region.shape[0], :region.shape[1]], out=region)
        return mask, int(round(x0)), int(round(y0))

    def _mask_pillow(self, text, size):
        """Fallback rasteriser (no complex-script shaping)."""
        Image, ImageDraw, ImageFont = self._pil
        font = ImageFont.truetype(self.font_path, size, index=self.font_index)
        x0, y0, x1, y1 = font.getbbox(text)
        w, h = max(1, int(x1 - x0) + 2), max(1, int(y1 - y0) + 2)
        img = Image.new("L", (w, h), 0)
        ImageDraw.Draw(img).text((-x0, -y0), text, font=font, fill=255)
        return np.array(img, dtype=np.uint8), int(x0), int(y0)

    def mask(self, text, size):
        """Cached alpha mask for text; returns (mask, dx, dy) around the pen point."""
        key = (text, int(size))
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        try:
            if self.engine == "harfbuzz":
                result = self._mask_harfbuzz(text, int(size))
            elif self.engine == "pillow":
                result = self._mask_pillow(text, int(size))
            else:
                return None
        except Exception as e:
            print(f"[BENGALI] Rendering failed ({e}); romanised text will be used.")
            self.engine = None
            return None
        if len(self._cache) > 256:
            self._cache.clear()
        self._cache[key] = result
        return result

    def text_width(self, text, size):
        data = self.mask(text, size)
        return 0 if data is None else data[0].shape[1]

    # -- drawing --------------------------------------------------------
    def draw(self, image, text, x, baseline_y, size, color, shadow=True):
        """
        Draw Bengali text with its baseline at baseline_y, left edge at x.
        Returns the drawn width in pixels, or 0 when nothing could be drawn.
        """
        data = self.mask(text, size)
        if data is None:
            return 0
        mask, dx, dy = data
        if shadow:
            _blend_mask(image, mask, x + dx + 2, baseline_y + dy + 2, (0, 0, 0))
        _blend_mask(image, mask, x + dx, baseline_y + dy, color)
        return mask.shape[1]


def _blend_mask(image, mask, x, y, color):
    """Alpha-blend a grayscale mask onto a BGR image at (x, y)."""
    ih, iw = image.shape[:2]
    mh, mw = mask.shape
    x, y = int(x), int(y)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(iw, x + mw), min(ih, y + mh)
    if x0 >= x1 or y0 >= y1:
        return
    sub = mask[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32) / 255.0
    alpha = sub[:, :, None]
    roi = image[y0:y1, x0:x1].astype(np.float32)
    col = np.array(color, dtype=np.float32).reshape(1, 1, 3)
    image[y0:y1, x0:x1] = (roi * (1.0 - alpha) + col * alpha).astype(np.uint8)


# Single shared renderer (font loading happens once, at import time).
BENGALI_RENDERER = BengaliTextRenderer()


def draw_bengali_text(image, bengali, roman, x, baseline_y, size=38,
                      color=(255, 255, 255), ascii_scale=0.85):
    """
    Draw Bengali text, falling back to romanised Bengali when no Bengali font
    is usable. Returns the width drawn.
    """
    if bengali and BENGALI_RENDERER.available:
        width = BENGALI_RENDERER.draw(image, bengali, x, baseline_y, size, color)
        if width:
            return width
    fallback = roman or bengali
    if not fallback:
        return 0
    cv2.putText(image, fallback, (x + 1, baseline_y + 1),
                cv2.FONT_HERSHEY_SIMPLEX, ascii_scale, (0, 0, 0), 3)
    cv2.putText(image, fallback, (x, baseline_y),
                cv2.FONT_HERSHEY_SIMPLEX, ascii_scale, color, 2)
    (tw, _), _ = cv2.getTextSize(fallback, cv2.FONT_HERSHEY_SIMPLEX, ascii_scale, 2)
    return tw


def bengali_text_width(bengali, roman, size=38, ascii_scale=0.85):
    """Width the Bengali (or romanised) text will occupy."""
    if bengali and BENGALI_RENDERER.available:
        width = BENGALI_RENDERER.text_width(bengali, size)
        if width:
            return width
    fallback = roman or bengali
    if not fallback:
        return 0
    (tw, _), _ = cv2.getTextSize(fallback, cv2.FONT_HERSHEY_SIMPLEX, ascii_scale, 2)
    return tw

# ============================================================
#  SPEECH CLIPS
#  Windows ships no Bengali or Hindi voice, so those languages are spoken
#  from clips pre-generated by generate-speech-audio.py. They play offline,
#  with no extra runtime dependency (Windows MCI via winmm).
# ============================================================

SPEECH_AUDIO_DIR = os.path.join(PROJECT_ROOT, "speech-audio")

LANGUAGE_NAMES = {"en": "English", "bn": "Bengali", "hi": "Hindi"}


def play_audio_file(path):
    """Play an audio file and wait for it to finish. True when it played."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        winmm = ctypes.windll.winmm

        def send(command):
            buffer = ctypes.create_unicode_buffer(255)
            return winmm.mciSendStringW(command, buffer, 254, None)

        alias = "isl_bengali"
        send(f"close {alias}")
        if send(f'open "{path}" type mpegvideo alias {alias}') != 0:
            return False
        try:
            send(f"play {alias} wait")
        finally:
            send(f"close {alias}")
        return True
    except Exception as e:
        print(f"[TTS] Could not play the speech clip: {e}")
        return False


class SpeechClips:
    """Index of pre-generated speech clips for one language, keyed by English label."""

    def __init__(self, language, directory=None):
        self.language = language
        directory = directory or os.path.join(SPEECH_AUDIO_DIR, language)
        self.directory = directory
        self.clips = {}
        index_path = os.path.join(directory, "index.json")
        if not os.path.exists(index_path):
            return
        try:
            with io.open(index_path, encoding="utf-8") as fh:
                data = json.load(fh)
            for label, filename in (data.get("clips") or {}).items():
                full = os.path.join(directory, filename)
                if os.path.exists(full):
                    self.clips[" ".join(label.split()).lower()] = full
        except Exception as e:
            print(f"[TTS] Could not read the {self.language} clip index: {e}")

    @property
    def available(self):
        return bool(self.clips)

    def clip_for(self, english_label):
        if not english_label:
            return None
        return self.clips.get(" ".join(str(english_label).split()).lower())


# ============================================================
#  VOICE OUTPUT
#  Speaks the recognised word on a background thread so the video
#  feed never freezes while the engine is talking.
# ============================================================

class SpeechWorker:
    """
    Speaks recognised words on a background thread, in the language chosen at
    start-up (English or Bengali).

    English uses Windows SAPI directly through win32com, because pyttsx3 only
    speaks reliably the first time: after the first runAndWait() its driver
    loop ends immediately and every later phrase stays silent. pyttsx3 remains
    a fallback, with a fresh engine per phrase for the same reason.

    Windows ships no Bengali or Hindi voice, so those are played from the
    clips generated by generate-speech-audio.py.
    """

    def __init__(self, rate=170, language="en", clips=None):
        self.enabled = False
        self.language = language if language in ("en", "bn", "hi") else "en"
        self.backend = None
        self.clips = clips or {}
        self.sapi_bengali = False
        self._queue = queue.Queue(maxsize=4)
        self._rate = rate
        # SAPI rate is -10..10, where 0 is roughly 200 wpm.
        self._sapi_rate = max(-10, min(10, round((rate - 200) / 25.0)))
        self._thread = None
        self._warned_no_bengali = False

        if _sapi_available():
            self.backend = "SAPI"
        elif pyttsx3 is not None:
            self.backend = "pyttsx3"
        else:
            print("[TTS] No speech engine available - voice output disabled.")
            return

        self.enabled = True
        self._thread = threading.Thread(target=self._run, name="tts", daemon=True)
        self._thread.start()

    def clips_for(self, language):
        library = self.clips.get(language)
        return library if (library is not None and library.available) else None

    # -- backend loops ---------------------------------------------------
    def _run(self):
        if self.backend == "SAPI":
            self._run_sapi()
        else:
            self._run_pyttsx3()

    def _run_sapi(self):
        import pythoncom
        import win32com.client
        pythoncom.CoInitialize()
        try:
            voice = win32com.client.Dispatch("SAPI.SpVoice")
            try:
                voice.Rate = self._sapi_rate
            except Exception:
                pass

            default_token = voice.Voice
            bengali_token = None
            try:
                for token in voice.GetVoices():
                    description = token.GetDescription().lower()
                    if "bengali" in description or "bangla" in description:
                        bengali_token = token
                        break
            except Exception:
                pass
            self.sapi_bengali = bengali_token is not None
            self._announce()

            while True:
                item = self._queue.get()
                if item is None:
                    break
                kind, text, clip = item
                try:
                    if kind == "clip":
                        if not play_audio_file(clip):
                            voice.Voice = default_token
                            voice.Speak(text, 0)
                    else:
                        voice.Voice = bengali_token if (kind == "bn" and bengali_token) else default_token
                        voice.Speak(text, 0)
                except Exception as e:
                    print(f"[TTS] Error while speaking: {e}")
        except Exception as e:
            print(f"[TTS] Voice output stopped ({e}).")
            self.enabled = False
        finally:
            try:
                pythoncom.CoUninitialize()
            except Exception:
                pass

    def _run_pyttsx3(self):
        self._announce()
        while True:
            item = self._queue.get()
            if item is None:
                break
            kind, text, clip = item
            if kind == "clip":
                if play_audio_file(clip):
                    continue
            engine = None
            try:
                # A new engine per phrase - a reused one only speaks once.
                engine = pyttsx3.init()
                engine.setProperty("rate", self._rate)
                engine.say(text)
                engine.runAndWait()
            except Exception as e:
                print(f"[TTS] Error while speaking: {e}")
            finally:
                if engine is not None:
                    try:
                        engine.stop()
                    except Exception:
                        pass
                    del engine

    def _announce(self):
        name = LANGUAGE_NAMES.get(self.language, self.language)
        if self.language == "en":
            print(f"[TTS] Voice output ready - English ({self.backend}).")
            return
        library = self.clips_for(self.language)
        if library is not None:
            print(f"[TTS] Voice output ready - {name} ({len(library.clips)} clips).")
        elif self.language == "bn" and self.sapi_bengali:
            print(f"[TTS] Voice output ready - Bengali ({self.backend} voice).")
        else:
            print(f"[TTS] No {name} speech available - run "
                  "'python generate-speech-audio.py' once to create the clips. "
                  "Falling back to the English voice.")

    # -- public API ------------------------------------------------------
    def say(self, english, translated=""):
        """Queue a recognised word. Dropped instead of queued when speech is busy."""
        if not self.enabled:
            return

        if self.language in ("bn", "hi"):
            library = self.clips_for(self.language)
            clip = library.clip_for(english) if library else None
            if clip:
                item = ("clip", translated or english, clip)
            elif self.language == "bn" and self.sapi_bengali and translated:
                item = ("bn", translated, None)
            else:
                if not self._warned_no_bengali:
                    name = LANGUAGE_NAMES.get(self.language, self.language)
                    print(f"[TTS] No {name} clip for {english!r} - speaking English instead.")
                    self._warned_no_bengali = True
                item = ("en", english, None)
        else:
            item = ("en", english, None)

        try:
            self._queue.put_nowait(item)
        except queue.Full:
            pass

    def shutdown(self):
        if self._thread is not None:
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass


def _sapi_available():
    """True when Windows SAPI can be driven directly (pywin32 present)."""
    if os.name != "nt":
        return False
    try:
        import pythoncom  # noqa: F401
        import win32com.client  # noqa: F401
        return True
    except Exception:
        return False


def get_body_reference_points(results):
    """
    Get stable body reference points using MediaPipe pose and face landmarks.
    All points are normalized and stable for gesture detection.
    """
    if not results.pose_landmarks:
        return None

    pose = results.pose_landmarks.landmark

    # Base MediaPipe pose landmarks
    left_shoulder = pose[11]
    right_shoulder = pose[12]
    left_hip = pose[23]
    right_hip = pose[24]
    left_ear_lm = pose[7]
    right_ear_lm = pose[8]

    # Helper function for calculating midpoint between two landmarks
    def midpoint(p1, p2):
        return ((p1.x + p2.x) / 2, (p1.y + p2.y) / 2)
    
    # Helper to calculate weighted point
    def weighted_point(p1_x, p1_y, p2_x, p2_y, w1, w2):
        return ((p1_x * w1 + p2_x * w2) / (w1 + w2), (p1_y * w1 + p2_y * w2) / (w1 + w2))

    # Calculate derived points
    left_shoulder_coord = (left_shoulder.x, left_shoulder.y)
    right_shoulder_coord = (right_shoulder.x, right_shoulder.y)
    left_hip_coord = (left_hip.x, left_hip.y)
    right_hip_coord = (right_hip.x, right_hip.y)

    neck_base = midpoint(left_shoulder, right_shoulder)
    hips_center = midpoint(left_hip, right_hip)
    
    collarbone_midpoint = neck_base  # Neck base accurately represents the collarbone midpoint
    mid_torso = ((neck_base[0] + hips_center[0]) / 2, (neck_base[1] + hips_center[1]) / 2)
    chest_center = ((neck_base[0] + mid_torso[0]) / 2, (neck_base[1] + mid_torso[1]) / 2)
    upper_chest = weighted_point(neck_base[0], neck_base[1], chest_center[0], chest_center[1], 2, 1) # 1/3 down from neck_base
    stomach = ((mid_torso[0] + hips_center[0]) / 2, (mid_torso[1] + hips_center[1]) / 2)

    return {
        "left_ear": (left_ear_lm.x, left_ear_lm.y),
        "right_ear": (right_ear_lm.x, right_ear_lm.y),
        "neck_base": neck_base,
        "collarbone_midpoint": collarbone_midpoint,
        "upper_chest": upper_chest,
        "chest_center": chest_center,
        "mid_torso": mid_torso,
        "stomach": stomach
    }

def detect_cheek_gesture(results):
    """Detect if index finger is on right cheek using face and hand landmarks"""
    if not results.face_landmarks or not results.right_hand_landmarks:
        return False, 0.0
    
    face_landmarks = results.face_landmarks.landmark
    right_hand = results.right_hand_landmarks.landmark
    
    # Get right cheek region from face landmarks
    cheek_landmarks = [
        face_landmarks[234],  # Right cheek
        face_landmarks[454],  # Right cheek area
        face_landmarks[264],  # Right cheekbone
    ]
    
    # Calculate cheek center (average position)
    cheek_center_x = sum([lm.x for lm in cheek_landmarks]) / len(cheek_landmarks)
    cheek_center_y = sum([lm.y for lm in cheek_landmarks]) / len(cheek_landmarks)
    
    # Get right index finger tip (landmark 8)
    index_tip = right_hand[8]
    
    # Check if index finger is near cheek (within threshold distance)
    distance_x = abs(index_tip.x - cheek_center_x)
    distance_y = abs(index_tip.y - cheek_center_y)
    
    # Threshold for "near" cheek (adjustable)
    threshold_x = 0.08  # ~8% of image width
    threshold_y = 0.08  # ~8% of image height
    
    # Check if index finger is extended (tip is above MCP)
    index_extended = index_tip.y < right_hand[5].y
    
    # Check if index finger is near cheek and extended
    is_near_cheek = (distance_x < threshold_x and distance_y < threshold_y and index_extended)
    
    # Calculate confidence based on distance (closer = higher confidence)
    if is_near_cheek:
        # Normalize distance to confidence (0-1)
        max_distance = (threshold_x + threshold_y) / 2
        actual_distance = (distance_x + distance_y) / 2
        confidence = 1.0 - (actual_distance / max_distance)
        confidence = max(0.5, min(1.0, confidence))  # Clamp between 0.5 and 1.0
        return True, confidence * 100
    else:
        return False, 0.0

def detect_both_palms_forward(results):
    """Detect if both palms are facing forward/outward"""
    if not results.left_hand_landmarks or not results.right_hand_landmarks:
        return False, 0.0
    
    left_hand = results.left_hand_landmarks.landmark
    right_hand = results.right_hand_landmarks.landmark
    
    # Check if both palms are facing forward (fingers extended, palm visible)
    # Palm forward: wrist is behind fingers (higher z or lower y for wrist)
    # Fingers extended: tips are in front of MCPs
    
    # Left hand checks
    left_wrist_behind = left_hand[0].z > left_hand[9].z  # Wrist behind middle MCP
    left_fingers_extended = (left_hand[8].y < left_hand[5].y and  # Index extended
                            left_hand[12].y < left_hand[9].y and  # Middle extended
                            left_hand[16].y < left_hand[13].y)     # Ring extended
    
    # Right hand checks
    right_wrist_behind = right_hand[0].z > right_hand[9].z
    right_fingers_extended = (right_hand[8].y < right_hand[5].y and
                              right_hand[12].y < right_hand[9].y and
                              right_hand[16].y < right_hand[13].y)
    
    # Both palms forward
    both_palms_forward = (left_wrist_behind and left_fingers_extended and
                         right_wrist_behind and right_fingers_extended)
    
    if both_palms_forward:
        # Calculate confidence based on how well conditions are met
        conditions = [left_wrist_behind, left_fingers_extended, 
                     right_wrist_behind, right_fingers_extended]
        confidence = sum(conditions) / len(conditions)
        return True, confidence * 100
    
    return False, 0.0

def detect_hands_intersection(results):
    if not results.left_hand_landmarks or not results.right_hand_landmarks or not results.face_landmarks:
        return False, 0.0

    left_hand = results.left_hand_landmarks.landmark
    right_hand = results.right_hand_landmarks.landmark
    face_landmarks = results.face_landmarks.landmark

    # Find topmost point of each hand
    left_top = min(left_hand, key=lambda lm: lm.y)
    right_top = min(right_hand, key=lambda lm: lm.y)

    # Calculate distance between topmost points
    distance = ((left_top.x - right_top.x)**2 + 
                (left_top.y - right_top.y)**2) ** 0.5

    intersection_threshold = 0.08

    # 🧠 NEW CONDITION: Must be above head
    nose = face_landmarks[4]          # Nose tip
    forehead = face_landmarks[10]     # Forehead center
    head_level_y = min(nose.y, forehead.y)

    hands_above_head = (
        left_top.y < head_level_y and
        right_top.y < head_level_y
    )

    if distance < intersection_threshold and hands_above_head:
        confidence = min(95.0, 80.0 + (15.0 * (1.0 - distance / intersection_threshold)))
        return True, confidence

    return False, 0.0

def detect_india_gesture(results):
    """Detect India gesture: Blue hand thumb above eyebrows AND blue hand above shoulder baseline"""
    if not results.left_hand_landmarks or not results.pose_landmarks or not results.face_landmarks:
        return False, 0.0
    
    left_hand = results.left_hand_landmarks.landmark  # Blue hand
    pose_landmarks = results.pose_landmarks.landmark
    face_landmarks = results.face_landmarks.landmark
    
    # Get shoulder baseline (average y-coordinate of left and right shoulders)
    # MediaPipe pose landmarks: 11 = left shoulder, 12 = right shoulder
    left_shoulder = pose_landmarks[11]
    right_shoulder = pose_landmarks[12]
    shoulder_baseline_y = (left_shoulder.y + right_shoulder.y) / 2
    
    # Get eyebrow level (average y-coordinate of eyebrow landmarks)
    # MediaPipe face landmarks for eyebrows:
    # Left eyebrow: 107 (outer), 66 (middle), 69 (inner)
    # Right eyebrow: 336 (outer), 296 (middle), 299 (inner)
    eyebrow_landmarks = [
        face_landmarks[107],  # Left eyebrow outer
        face_landmarks[66],   # Left eyebrow middle
        face_landmarks[69],   # Left eyebrow inner
        face_landmarks[336], # Right eyebrow outer
        face_landmarks[296],  # Right eyebrow middle
        face_landmarks[299]   # Right eyebrow inner
    ]
    eyebrow_y_coords = [lm.y for lm in eyebrow_landmarks]
    eyebrow_baseline_y = sum(eyebrow_y_coords) / len(eyebrow_y_coords)
    
    # Get blue hand thumb (landmark 4 is thumb tip)
    blue_hand_thumb = left_hand[4]  # Thumb tip
    thumb_y = blue_hand_thumb.y
    
    # Condition 1: Blue hand thumb must be above eyebrows
    thumb_above_eyebrows = thumb_y < eyebrow_baseline_y
    
    if not thumb_above_eyebrows:
        return False, 0.0
    
    # Condition 2: Blue hand must be above shoulder baseline
    # Find the topmost point of the left hand
    left_hand_topmost = left_hand[0]
    left_hand_topmost_y = left_hand[0].y
    
    for landmark in left_hand:
        if landmark.y < left_hand_topmost_y:
            left_hand_topmost = landmark
            left_hand_topmost_y = landmark.y
    
    hand_above_shoulder = left_hand_topmost_y < shoulder_baseline_y
    
    if not hand_above_shoulder:
        return False, 0.0
    
    # Both conditions must be met
    if thumb_above_eyebrows and hand_above_shoulder:
        # Calculate confidence based on how well conditions are met
        # Distance of thumb above eyebrows
        distance_above_eyebrows = eyebrow_baseline_y - thumb_y
        eyebrow_confidence = min(1.0, distance_above_eyebrows / 0.05)  # Normalize by reasonable distance
        
        # Distance of hand above shoulder
        distance_above_shoulder = shoulder_baseline_y - left_hand_topmost_y
        shoulder_confidence = min(1.0, distance_above_shoulder / 0.1)  # Normalize by reasonable distance
        
        confidence = 70.0 + (15.0 * eyebrow_confidence) + (15.0 * shoulder_confidence)
        confidence = min(95.0, confidence)
        return True, confidence
    
    return False, 0.0

def detect_female_gesture(results):
    """Detect Female gesture: Blue hand TOUCHING the nose"""
    if not results.left_hand_landmarks or not results.face_landmarks:
        return False, 0.0
    
    left_hand = results.left_hand_landmarks.landmark  # Blue hand (dominant hand)
    face_landmarks = results.face_landmarks.landmark
    
    # Get nose tip (landmark 4) - the main point to touch
    nose_tip = face_landmarks[4]  # Nose tip
    
    # Focus on fingertips that can actually touch the nose
    # Primary: Index finger tip (most common for pointing/touching)
    # Secondary: Thumb tip, Middle finger tip
    hand_touch_points = [
        left_hand[8],   # Index tip (primary)
        left_hand[4],   # Thumb tip
        left_hand[12],  # Middle tip
    ]
    
    # Strict threshold for TOUCHING (much smaller - actual contact)
    touch_threshold = 0.04  # ~4% of image size - requires actual touching
    
    # Check if any fingertip is TOUCHING the nose
    min_distance = float('inf')
    touch_count = 0
    
    for touch_point in hand_touch_points:
        # Calculate distance to nose tip
        distance_x = abs(touch_point.x - nose_tip.x)
        distance_y = abs(touch_point.y - nose_tip.y)
        distance = (distance_x ** 2 + distance_y ** 2) ** 0.5
        
        min_distance = min(min_distance, distance)
        
        if distance < touch_threshold:
            touch_count += 1
    
    # Only detect if hand is actually TOUCHING the nose
    if touch_count >= 1:  # At least one fingertip is touching nose
        # Calculate confidence based on how close the touch is
        confidence = min(95.0, 75.0 + (20.0 * (1.0 - min_distance / touch_threshold)))
        return True, confidence
    
    return False, 0.0

def detect_male_gesture(results):
    """Detect Male gesture: Blue hand TOUCHING the lips"""
    if not results.left_hand_landmarks or not results.face_landmarks:
        return False, 0.0
    
    left_hand = results.left_hand_landmarks.landmark  # Blue hand (dominant hand)
    face_landmarks = results.face_landmarks.landmark
    
    # Get lip/mouth center - use actual lip landmarks if available
    nose_tip = face_landmarks[4]  # Nose tip
    
    # Estimate mouth position (below nose)
    lip_center_x = nose_tip.x
    lip_center_y = nose_tip.y + 0.04  # Mouth is below nose
    
    # Try to get actual mouth landmarks if available (MediaPipe face mesh has 468 points)
    # Upper lip: landmark 13, Lower lip: landmark 14
    if len(face_landmarks) > 14:
        upper_lip = face_landmarks[13]
        lower_lip = face_landmarks[14]
        lip_center_x = (upper_lip.x + lower_lip.x) / 2
        lip_center_y = (upper_lip.y + lower_lip.y) / 2
    
    # Focus on fingertips that can actually touch the lips
    # Primary: Index finger tip (most common for pointing/touching)
    # Secondary: Thumb tip, Middle finger tip
    hand_touch_points = [
        left_hand[8],   # Index tip (primary)
        left_hand[4],   # Thumb tip
        left_hand[12],  # Middle tip
    ]
    
    # Strict threshold for TOUCHING (much smaller - actual contact)
    touch_threshold = 0.04  # ~4% of image size - requires actual touching
    
    # Check if any fingertip is TOUCHING the lips
    min_distance = float('inf')
    touch_count = 0
    
    for touch_point in hand_touch_points:
        # Calculate distance to lip center
        distance_x = abs(touch_point.x - lip_center_x)
        distance_y = abs(touch_point.y - lip_center_y)
        distance = (distance_x ** 2 + distance_y ** 2) ** 0.5
        
        min_distance = min(min_distance, distance)
        
        if distance < touch_threshold:
            touch_count += 1
    
    # Only detect if hand is actually TOUCHING the lips
    if touch_count >= 1:  # At least one fingertip is touching lips
        # Calculate confidence based on how close the touch is
        confidence = min(95.0, 75.0 + (20.0 * (1.0 - min_distance / touch_threshold)))
        return True, confidence
    
    return False, 0.0

def detect_thank_you_gesture(results):
    """Detect Thank you gesture: Blue hand TOUCHING the chin"""
    if not results.left_hand_landmarks or not results.face_landmarks:
        return False, 0.0
    
    left_hand = results.left_hand_landmarks.landmark  # Blue hand (dominant hand)
    face_landmarks = results.face_landmarks.landmark
    
    # Get chin position - chin is at the lower part of the face
    # MediaPipe face mesh: chin tip is typically around landmark 175 or 199
    # We can also estimate chin position from nose tip (chin is below nose)
    nose_tip = face_landmarks[4]  # Nose tip
    
    # Estimate chin position (below nose, further down)
    chin_x = nose_tip.x
    chin_y = nose_tip.y + 0.08  # Chin is below nose (about 8% of face height)
    
    # Try to get actual chin landmark if available (MediaPipe face mesh has 468 points)
    # Chin tip is typically at landmark 175 or 199
    if len(face_landmarks) > 175:
        chin_landmark = face_landmarks[175]  # Chin tip
        chin_x = chin_landmark.x
        chin_y = chin_landmark.y
    
    # Focus on fingertips that can actually touch the chin
    # Primary: Index finger tip (most common for pointing/touching)
    # Secondary: Thumb tip, Middle finger tip
    hand_touch_points = [
        left_hand[8],   # Index tip (primary)
        left_hand[4],   # Thumb tip
        left_hand[12],  # Middle tip
    ]
    
    # Strict threshold for TOUCHING (much smaller - actual contact)
    touch_threshold = 0.04  # ~4% of image size - requires actual touching
    
    # Check if any fingertip is TOUCHING the chin
    min_distance = float('inf')
    touch_count = 0
    
    for touch_point in hand_touch_points:
        # Calculate distance to chin
        distance_x = abs(touch_point.x - chin_x)
        distance_y = abs(touch_point.y - chin_y)
        distance = (distance_x ** 2 + distance_y ** 2) ** 0.5
        
        min_distance = min(min_distance, distance)
        
        if distance < touch_threshold:
            touch_count += 1
    
    # Only detect if hand is actually TOUCHING the chin
    if touch_count >= 1:  # At least one fingertip is touching chin
        # Calculate confidence based on how close the touch is
        confidence = min(95.0, 75.0 + (20.0 * (1.0 - min_distance / touch_threshold)))
        return True, confidence
    
    return False, 0.0

def detect_namaste_gesture(results):
    """
    Rule-based gesture recognizer for 'Namaste' / 'Prayer Hands' gesture.
    Uses MediaPipe landmarks with shoulder-width normalization.
    
    Returns: (bool, float) - (detected, confidence)
    """
    # Check if all required landmarks are available
    if not results.pose_landmarks:
        return False, 0.0
    if not results.left_hand_landmarks or not results.right_hand_landmarks:
        return False, 0.0
    if not results.face_landmarks:
        return False, 0.0
    
    # Get pose landmarks
    pose = results.pose_landmarks.landmark
    
    # MediaPipe pose landmark indices
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    
    # Get shoulder positions
    left_shoulder = pose[LEFT_SHOULDER]
    right_shoulder = pose[RIGHT_SHOULDER]
    
    # Rule 1: Shoulder Width Normalization
    shoulder_width = np.sqrt(
        (right_shoulder.x - left_shoulder.x) ** 2 + 
        (right_shoulder.y - left_shoulder.y) ** 2
    )
    
    if shoulder_width < 0.05:  # Too small, likely not detected properly
        return False, 0.0
    
    # Get hand landmarks
    left_hand = results.left_hand_landmarks.landmark
    right_hand = results.right_hand_landmarks.landmark
    
    # Hand landmark indices
    WRIST = 0
    INDEX_MCP = 5
    INDEX_TIP = 8
    MIDDLE_TIP = 12
    RING_TIP = 16
    PINKY_TIP = 20
    
    # Get key points
    left_wrist = left_hand[WRIST]
    right_wrist = right_hand[WRIST]
    left_index_mcp = left_hand[INDEX_MCP]
    right_index_mcp = right_hand[INDEX_MCP]
    left_index_tip = left_hand[INDEX_TIP]
    right_index_tip = right_hand[INDEX_TIP]
    
    # Get pose wrist positions (for forearm angle calculation)
    pose_left_wrist = pose[LEFT_WRIST]
    pose_right_wrist = pose[RIGHT_WRIST]
    pose_left_elbow = pose[LEFT_ELBOW]
    pose_right_elbow = pose[RIGHT_ELBOW]
    
    # Get nose for angle calculation
    face_landmarks = results.face_landmarks.landmark
    nose_tip = face_landmarks[4]  # Nose tip
    
    # Helper function to calculate distance
    def distance(p1, p2):
        return np.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)
    
    # Helper function to calculate angle between three points (in degrees)
    def calculate_angle(p1, p2, p3):
        """Calculate angle at p2 formed by p1-p2-p3"""
        # Vector from p2 to p1
        v1 = np.array([p1.x - p2.x, p1.y - p2.y])
        # Vector from p2 to p3
        v2 = np.array([p3.x - p2.x, p3.y - p2.y])
        
        # Calculate angle using dot product
        dot_product = np.dot(v1, v2)
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        
        if norm1 == 0 or norm2 == 0:
            return 180.0  # Invalid angle
        
        cos_angle = np.clip(dot_product / (norm1 * norm2), -1.0, 1.0)
        angle_rad = np.arccos(cos_angle)
        angle_deg = np.degrees(angle_rad)
        
        return angle_deg
    
    # Rule 2: Wrist Distance Rule
    wrist_distance = distance(left_wrist, right_wrist)
    wrist_threshold = 0.20 * shoulder_width
    rule2_pass = wrist_distance < wrist_threshold
    
    # Rule 3: Palm Center Proximity Rule
    palm_distance = distance(left_index_mcp, right_index_mcp)
    palm_threshold = 0.18 * shoulder_width
    rule3_pass = palm_distance < palm_threshold
    
    # Rule 4: Finger Symmetry Rule
    # Check y-coordinates of fingertips (vertical alignment)
    y_diff = abs(left_index_tip.y - right_index_tip.y)
    y_threshold = 0.10 * shoulder_width
    y_symmetry = y_diff < y_threshold
    
    # Check x-coordinates overlap (horizontal alignment)
    x_diff = abs(left_index_tip.x - right_index_tip.x)
    x_threshold = 0.12 * shoulder_width
    x_symmetry = x_diff < x_threshold
    
    rule4_pass = y_symmetry and x_symmetry
    
    # Rule 5: Forearm Angle Rule
    # Calculate forearm angles toward nose
    left_forearm_angle = calculate_angle(pose_left_elbow, pose_left_wrist, nose_tip)
    right_forearm_angle = calculate_angle(pose_right_elbow, pose_right_wrist, nose_tip)
    
    angle_difference = abs(left_forearm_angle - right_forearm_angle)
    rule5_pass = angle_difference < 15.0
    
    # Rule 6: Wrist Height Rule
    wrist_height_diff = abs(left_wrist.y - right_wrist.y)
    height_threshold = 0.08 * shoulder_width
    rule6_pass = wrist_height_diff < height_threshold
    
    # Rule 7: Hand Orientation Rule
    # Fingertips must be above wrists (hands upright)
    left_hand_upright = left_index_tip.y < left_wrist.y
    right_hand_upright = right_index_tip.y < right_wrist.y
    rule7_pass = left_hand_upright and right_hand_upright
    
    # Check if ALL rules pass
    all_rules_pass = (
        rule2_pass and rule3_pass and rule4_pass and 
        rule5_pass and rule6_pass and rule7_pass
    )
    
    if all_rules_pass:
        # Calculate confidence based on how well each rule is satisfied
        # Closer to thresholds = higher confidence
        confidence_scores = []
        
        # Rule 2 confidence (wrist distance - closer is better)
        if wrist_distance > 0:
            rule2_conf = min(100.0, 100.0 * (1.0 - wrist_distance / wrist_threshold))
        else:
            rule2_conf = 100.0
        confidence_scores.append(rule2_conf)
        
        # Rule 3 confidence (palm distance - closer is better)
        if palm_distance > 0:
            rule3_conf = min(100.0, 100.0 * (1.0 - palm_distance / palm_threshold))
        else:
            rule3_conf = 100.0
        confidence_scores.append(rule3_conf)
        
        # Rule 4 confidence (symmetry - better alignment = higher)
        y_conf = min(100.0, 100.0 * (1.0 - y_diff / y_threshold)) if y_threshold > 0 else 100.0
        x_conf = min(100.0, 100.0 * (1.0 - x_diff / x_threshold)) if x_threshold > 0 else 100.0
        rule4_conf = (y_conf + x_conf) / 2.0
        confidence_scores.append(rule4_conf)
        
        # Rule 5 confidence (angle difference - smaller is better)
        rule5_conf = min(100.0, 100.0 * (1.0 - angle_difference / 15.0))
        confidence_scores.append(rule5_conf)
        
        # Rule 6 confidence (height difference - smaller is better)
        rule6_conf = min(100.0, 100.0 * (1.0 - wrist_height_diff / height_threshold)) if height_threshold > 0 else 100.0
        confidence_scores.append(rule6_conf)
        
        # Rule 7 is binary (pass/fail), so give it full confidence if passed
        confidence_scores.append(100.0)
        
        # Average confidence
        overall_confidence = sum(confidence_scores) / len(confidence_scores)
        
        return True, min(95.0, overall_confidence)
    
    return False, 0.0

def detect_sibling_gesture(results):
    """
    Detect Sibling (Brother) gesture: Dominant hand's middle finger touches same-side shoulder.
    - If right hand (green) is dominant → middle finger touches RIGHT shoulder (orange landmark)
    - If left hand (blue) is dominant → middle finger touches LEFT shoulder (orange landmark)
    """
    if not results.pose_landmarks:
        return False, 0.0
    
    # MediaPipe pose landmark indices
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    
    # MediaPipe hand landmark indices
    MIDDLE_TIP = 12  # Middle finger tip
    
    pose = results.pose_landmarks.landmark
    left_shoulder = pose[LEFT_SHOULDER]
    right_shoulder = pose[RIGHT_SHOULDER]
    
    # Helper function to calculate distance
    def distance(p1, p2):
        return np.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)
    
    # Check right hand (green) middle finger touching RIGHT shoulder
    if results.right_hand_landmarks:
        right_hand = results.right_hand_landmarks.landmark
        right_middle_tip = right_hand[MIDDLE_TIP]
        
        # Check if right middle finger is touching right shoulder
        dist = distance(right_middle_tip, right_shoulder)
        touch_threshold = 0.04  # ~4% of image size - requires actual touching
        
        if dist < touch_threshold:
            # Calculate confidence based on how close the touch is
            confidence = min(95.0, 75.0 + (20.0 * (1.0 - dist / touch_threshold)))
            return True, confidence
    
    # Check left hand (blue) middle finger touching LEFT shoulder
    if results.left_hand_landmarks:
        left_hand = results.left_hand_landmarks.landmark
        left_middle_tip = left_hand[MIDDLE_TIP]
        
        # Check if left middle finger is touching left shoulder
        dist = distance(left_middle_tip, left_shoulder)
        touch_threshold = 0.04  # ~4% of image size - requires actual touching
        
        if dist < touch_threshold:
            # Calculate confidence based on how close the touch is
            confidence = min(95.0, 75.0 + (20.0 * (1.0 - dist / touch_threshold)))
            return True, confidence
    
    return False, 0.0


def detect_welcome_gesture(results):
    """
    Detect Welcome gesture:
    Green hand (right hand) middle finger touching LEFT shoulder (opposite side).
    """
    if not results.pose_landmarks or not results.right_hand_landmarks:
        return False, 0.0

    LEFT_SHOULDER = 11
    MIDDLE_TIP = 12

    pose = results.pose_landmarks.landmark
    left_shoulder = pose[LEFT_SHOULDER]

    right_hand = results.right_hand_landmarks.landmark
    right_middle_tip = right_hand[MIDDLE_TIP]

    def distance(p1, p2):
        return np.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)

    dist = distance(right_middle_tip, left_shoulder)

    touch_threshold = 0.04

    if dist < touch_threshold:
        confidence = min(95.0, 75.0 + (20.0 * (1.0 - dist / touch_threshold)))
        return True, confidence

    return False, 0.0

def detect_doctor_gesture(results):
    """
    Detect Doctor gesture: Hardcore brute force - Blue hand touches anywhere in shoulder width region.
    - Blue hand (blue dot) touches shoulder width region = Doctor detected
    """
    if not results.left_hand_landmarks or not results.pose_landmarks:
        return False, 0.0
    
    left_hand = results.left_hand_landmarks.landmark  # Blue hand (dominant hand)
    pose_landmarks = results.pose_landmarks.landmark
    
    # Get shoulder landmarks
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    left_shoulder = pose_landmarks[LEFT_SHOULDER]
    right_shoulder = pose_landmarks[RIGHT_SHOULDER]
    
    # Calculate shoulder width (distance between left and right shoulders)
    shoulder_width = np.sqrt(
        (right_shoulder.x - left_shoulder.x) ** 2 + 
        (right_shoulder.y - left_shoulder.y) ** 2
    )
    
    if shoulder_width < 0.05:  # Too small, likely not detected properly
        return False, 0.0
    
    # Calculate shoulder baseline (average y-coordinate)
    shoulder_baseline_y = (left_shoulder.y + right_shoulder.y) / 2
    
    # Get blue hand's fingertips that can touch
    blue_thumb_tip = left_hand[4]   # Thumb tip
    blue_index_tip = left_hand[8]   # Index tip
    blue_middle_tip = left_hand[12] # Middle tip
    blue_wrist = left_hand[0]       # Wrist
    
    # Helper function to calculate distance
    def distance(p1, p2):
        return np.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)
    
    # Check if blue hand is within shoulder width region
    # Define shoulder width region: between left and right shoulders, with some vertical tolerance
    shoulder_region_threshold = 0.15 * shoulder_width  # 15% of shoulder width for touch detection
    vertical_tolerance = 0.10 * shoulder_width  # 10% vertical tolerance
    
    # Check if any blue hand point is touching the shoulder width region
    min_distance = float('inf')
    touch_detected = False
    
    # Check all hand points against both shoulders
    hand_points = [blue_thumb_tip, blue_index_tip, blue_middle_tip, blue_wrist]
    
    for hand_point in hand_points:
        # Distance to left shoulder
        dist_to_left = distance(hand_point, left_shoulder)
        # Distance to right shoulder
        dist_to_right = distance(hand_point, right_shoulder)
        # Check if within shoulder width region (between shoulders or near them)
        # Also check if at similar height (within vertical tolerance)
        height_diff = abs(hand_point.y - shoulder_baseline_y)
        
        # Check if point is within shoulder width region
        # Method 1: Close to either shoulder landmark
        if dist_to_left < shoulder_region_threshold or dist_to_right < shoulder_region_threshold:
            if height_diff < vertical_tolerance:
                min_distance = min(min_distance, min(dist_to_left, dist_to_right))
                touch_detected = True
        
        # Method 2: Point is between shoulders horizontally and at shoulder height
        if (min(left_shoulder.x, right_shoulder.x) <= hand_point.x <= max(left_shoulder.x, right_shoulder.x)):
            if height_diff < vertical_tolerance:
                # Calculate distance to shoulder line
                dist_to_shoulder_line = height_diff
                min_distance = min(min_distance, dist_to_shoulder_line)
                touch_detected = True
    
    if touch_detected:
        # Calculate confidence based on how close the touch is
        confidence = min(95.0, 75.0 + (20.0 * (1.0 - min_distance / shoulder_region_threshold)))
        return True, confidence
    
    return False, 0.0

def detect_water_gesture(results):
    """
    Detect Water gesture: Green hand (right hand) goes inside the mouth hole for a long time.
    - Green hand (right hand) inside mouth region = "i want water"
    """
    if not results.right_hand_landmarks or not results.face_landmarks:
        return False, 0.0
    
    right_hand = results.right_hand_landmarks.landmark  # Green hand
    face_landmarks = results.face_landmarks.landmark
    
    # Get mouth landmarks - MediaPipe face mesh has 468 points
    # Mouth landmarks: upper lip, lower lip, mouth corners
    # Common mouth landmarks:
    # Upper lip center: around 13
    # Lower lip center: around 14
    # Mouth corners: around 61 (left) and 291 (right) or 78 (left) and 308 (right)
    
    nose_tip = face_landmarks[4]  # Nose tip for reference
    
    # Estimate mouth region if specific landmarks not available
    # Mouth is below nose
    mouth_center_x = nose_tip.x
    mouth_center_y = nose_tip.y + 0.05  # Mouth is below nose
    
    # Try to get actual mouth landmarks
    upper_lip_y = mouth_center_y - 0.02
    lower_lip_y = mouth_center_y + 0.02
    mouth_left_x = mouth_center_x - 0.03
    mouth_right_x = mouth_center_x + 0.03
    
    # Try to get actual mouth landmarks if available
    if len(face_landmarks) > 14:
        # Try to find mouth landmarks
        # Upper lip: landmark 13
        # Lower lip: landmark 14
        if len(face_landmarks) > 13:
            upper_lip = face_landmarks[13]
            upper_lip_y = upper_lip.y
            mouth_center_x = upper_lip.x
        
        if len(face_landmarks) > 14:
            lower_lip = face_landmarks[14]
            lower_lip_y = lower_lip.y
            mouth_center_x = (mouth_center_x + lower_lip.x) / 2
        
        # Try to get mouth corners for width
        # Left corner: around 61 or 78
        # Right corner: around 291 or 308
        if len(face_landmarks) > 78:
            mouth_left = face_landmarks[78]  # Left mouth corner
            mouth_left_x = mouth_left.x
        if len(face_landmarks) > 308:
            mouth_right = face_landmarks[308]  # Right mouth corner
            mouth_right_x = mouth_right.x
    
    # Get green hand points (fingertips and wrist)
    green_hand_points = [
        right_hand[4],   # Thumb tip
        right_hand[8],   # Index tip
        right_hand[12],  # Middle tip
        right_hand[16],  # Ring tip
        right_hand[20],  # Pinky tip
        right_hand[0],   # Wrist
    ]
    
    # Check if any green hand point is inside the mouth region
    # Inside mouth means:
    # 1. X coordinate is between mouth_left_x and mouth_right_x
    # 2. Y coordinate is between upper_lip_y and lower_lip_y
    # 3. Or very close to mouth center
    
    points_inside_mouth = 0
    min_distance_to_mouth = float('inf')
    
    for hand_point in green_hand_points:
        # Check if point is horizontally within mouth width
        x_inside = mouth_left_x <= hand_point.x <= mouth_right_x
        
        # Check if point is vertically within mouth height (between upper and lower lip)
        y_inside = upper_lip_y <= hand_point.y <= lower_lip_y
        
        # Also check if point is very close to mouth center (within threshold)
        distance_to_center = np.sqrt(
            (hand_point.x - mouth_center_x) ** 2 + 
            (hand_point.y - mouth_center_y) ** 2
        )
        close_to_center = distance_to_center < 0.05  # 5% of image size
        
        # Point is inside mouth if it's within mouth boundaries OR very close to center
        if (x_inside and y_inside) or close_to_center:
            points_inside_mouth += 1
            min_distance_to_mouth = min(min_distance_to_mouth, distance_to_center)
    
    # Require at least 1 point inside mouth for detection
    if points_inside_mouth >= 1:
        # Calculate confidence based on how many points are inside and how close
        confidence = min(95.0, 70.0 + (25.0 * (points_inside_mouth / len(green_hand_points))))
        if min_distance_to_mouth < 0.05:
            confidence = min(95.0, confidence + 10.0)
        return True, confidence
    
    return False, 0.0

def detect_my_name_is(results):
    """
    Detect 'My name is' gesture:
    Right hand (green) fingertips touching/resting on the left forearm.
    Left forearm = line segment from left elbow (pose lm 13) to left wrist (pose lm 15).
    """
    if not results.right_hand_landmarks or not results.pose_landmarks:
        return False, 0.0

    right_hand = results.right_hand_landmarks.landmark
    pose      = results.pose_landmarks.landmark

    LEFT_ELBOW = 13
    LEFT_WRIST = 15
    elbow = pose[LEFT_ELBOW]
    wrist = pose[LEFT_WRIST]

    # Vector along forearm (elbow → wrist)
    ax = wrist.x - elbow.x
    ay = wrist.y - elbow.y
    arm_len_sq = ax*ax + ay*ay
    if arm_len_sq < 0.0001:
        return False, 0.0

    def dist_to_forearm(pt):
        """Perpendicular distance from pt to the elbow-wrist segment."""
        bx = pt.x - elbow.x
        by = pt.y - elbow.y
        t  = max(0.0, min(1.0, (bx*ax + by*ay) / arm_len_sq))
        cx = elbow.x + t * ax
        cy = elbow.y + t * ay
        return np.sqrt((pt.x - cx)**2 + (pt.y - cy)**2)

    # Check index tip (8) and middle tip (12) of right hand
    TOUCH_THRESH = 0.09  # ~9% of frame — adjust if needed
    d_index  = dist_to_forearm(right_hand[8])
    d_middle = dist_to_forearm(right_hand[12])
    min_dist = min(d_index, d_middle)

    if min_dist < TOUCH_THRESH:
        confidence = min(92.0, 75.0 + 17.0 * (1.0 - min_dist / TOUCH_THRESH))
        return True, confidence

    return False, 0.0

def detect_difficult_gesture(results):
    """
    Detect 'Difficult' gesture:
    Both hands closed fists in front of chest (boxing stance), fists facing each other.
    Subtitle: 'This is the sign for difficult' — like indicating boxing.
    """
    if not results.right_hand_landmarks or not results.left_hand_landmarks:
        return False, 0.0

    rh = results.right_hand_landmarks.landmark
    lh = results.left_hand_landmarks.landmark

    def is_fist(hand):
        """All 4 fingers (index-pinky) folded: tip.y > pip.y"""
        return (hand[8].y  > hand[6].y  and   # index
                hand[12].y > hand[10].y and   # middle
                hand[16].y > hand[14].y and   # ring
                hand[20].y > hand[18].y)       # pinky

    if not (is_fist(rh) and is_fist(lh)):
        return False, 0.0

    # Both hands roughly at same height
    y_diff = abs(rh[9].y - lh[9].y)
    if y_diff > 0.15:
        return False, 0.0

    # Both hands in front of chest — not too wide apart
    x_diff = abs(rh[9].x - lh[9].x)
    if x_diff > 0.55:
        return False, 0.0

    confidence = min(88.0, 72.0 + 16.0 * (1.0 - y_diff / 0.15))
    return True, confidence


def detect_sorry_gesture(results):
    """
    Sorry gesture:
    Blue hand (left hand) closed fist touching chest_center.
    """
    if not results.left_hand_landmarks or not results.pose_landmarks:
        return False, 0.0

    ref_points = get_body_reference_points(results)
    if not ref_points:
        return False, 0.0

    left_hand = results.left_hand_landmarks.landmark
    pose = results.pose_landmarks.landmark

    chest_x, chest_y = ref_points["chest_center"]

    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    left_shoulder = pose[LEFT_SHOULDER]
    right_shoulder = pose[RIGHT_SHOULDER]

    shoulder_width = np.sqrt(
        (right_shoulder.x - left_shoulder.x) ** 2 +
        (right_shoulder.y - left_shoulder.y) ** 2
    )

    if shoulder_width < 0.05:
        return False, 0.0

    # Check closed fist
    def is_fist(hand):
        return (hand[8].y  > hand[6].y and
                hand[12].y > hand[10].y and
                hand[16].y > hand[14].y and
                hand[20].y > hand[18].y)

    if not is_fist(left_hand):
        return False, 0.0

    # Use middle MCP (9) as contact reference
    contact_point = left_hand[9]

    dist = np.sqrt(
        (contact_point.x - chest_x) ** 2 +
        (contact_point.y - chest_y) ** 2
    )

    threshold = 0.10 * shoulder_width

    if dist < threshold:
        confidence = min(95.0, 75.0 + (20.0 * (1.0 - dist / threshold)))
        return True, confidence

    return False, 0.0
def detect_blind_gesture(results):
    """
    Blind gesture:
    Green hand (right hand) index finger extended
    touching right eye region.
    """
    if not results.right_hand_landmarks or not results.face_landmarks:
        return False, 0.0

    right_hand = results.right_hand_landmarks.landmark
    face = results.face_landmarks.landmark

    # Right eye landmarks (approx center)
    right_eye_points = [
        face[33],   # outer
        face[160],  # upper
        face[158],  # lower
        face[133],  # inner
    ]

    eye_x = sum(p.x for p in right_eye_points) / len(right_eye_points)
    eye_y = sum(p.y for p in right_eye_points) / len(right_eye_points)

    # Shoulder normalization
    if not results.pose_landmarks:
        return False, 0.0

    pose = results.pose_landmarks.landmark
    left_sh = pose[11]
    right_sh = pose[12]

    shoulder_width = np.sqrt(
        (right_sh.x - left_sh.x)**2 +
        (right_sh.y - left_sh.y)**2
    )

    if shoulder_width < 0.05:
        return False, 0.0

    # Index extended, others folded
    index_extended = right_hand[8].y < right_hand[6].y
    others_folded = (right_hand[12].y > right_hand[10].y and
                     right_hand[16].y > right_hand[14].y and
                     right_hand[20].y > right_hand[18].y)

    if not (index_extended and others_folded):
        return False, 0.0

    index_tip = right_hand[8]

    dist = np.sqrt(
        (index_tip.x - eye_x)**2 +
        (index_tip.y - eye_y)**2
    )

    threshold = 0.10 * shoulder_width

    if dist < threshold:
        confidence = min(95.0, 75.0 + (20.0 * (1.0 - dist / threshold)))
        return True, confidence

    return False, 0.0



def detect_hungry_gesture(results):
    """
    Hungry gesture:
    Blue hand touching stomach reference point.
    """
    if not results.left_hand_landmarks or not results.pose_landmarks:
        return False, 0.0

    ref_points = get_body_reference_points(results)
    if not ref_points:
        return False, 0.0

    left_hand = results.left_hand_landmarks.landmark
    pose = results.pose_landmarks.landmark

    stomach_x, stomach_y = ref_points["stomach"]

    left_sh = pose[11]
    right_sh = pose[12]

    shoulder_width = np.sqrt(
        (right_sh.x - left_sh.x)**2 +
        (right_sh.y - left_sh.y)**2
    )

    if shoulder_width < 0.05:
        return False, 0.0

    # Use multiple palm contact points
    contact_points = [
        left_hand[9],   # middle MCP
        left_hand[0],   # wrist
        left_hand[5]    # index MCP
    ]

    threshold = 0.15 * shoulder_width

    min_dist = float("inf")
    for pt in contact_points:
        dist = np.sqrt(
            (pt.x - stomach_x)**2 +
            (pt.y - stomach_y)**2
        )
        min_dist = min(min_dist, dist)

    if min_dist < threshold:
        confidence = min(95.0, 75.0 + (20.0 * (1.0 - min_dist / threshold)))
        return True, confidence

    return False, 0.0
    

def detect_strong_gesture(results):
    """
    Strong gesture:
    Blue hand (left hand) touching right elbow.
    """
    if not results.left_hand_landmarks or not results.pose_landmarks:
        return False, 0.0

    left_hand = results.left_hand_landmarks.landmark
    pose = results.pose_landmarks.landmark

    RIGHT_ELBOW = 14
    right_elbow = pose[RIGHT_ELBOW]

    left_sh = pose[11]
    right_sh = pose[12]

    shoulder_width = np.sqrt(
        (right_sh.x - left_sh.x)**2 +
        (right_sh.y - left_sh.y)**2
    )

    if shoulder_width < 0.05:
        return False, 0.0

    # Use middle MCP or wrist for contact
    contact_points = [
        left_hand[9],   # middle MCP
        left_hand[0],   # wrist
    ]

    threshold = 0.12 * shoulder_width
    min_dist = float("inf")

    for pt in contact_points:
        dist = np.sqrt(
            (pt.x - right_elbow.x)**2 +
            (pt.y - right_elbow.y)**2
        )
        min_dist = min(min_dist, dist)

    if min_dist < threshold:
        confidence = min(95.0, 75.0 + (20.0 * (1.0 - min_dist / threshold)))
        return True, confidence

    return False, 0.0

def detect_head_gesture(results, head_history):
    """Detect head gestures: nod (up/down) = Yes, rotate (left/right) = No"""
    if not results.face_landmarks:
        return None, 0.0
    
    face_landmarks = results.face_landmarks.landmark
    
    # Use nose tip (landmark 4) and forehead (landmark 10) for head position
    nose_tip = face_landmarks[4]  # Nose tip
    forehead = face_landmarks[10]  # Forehead center
    
    # Calculate head center position
    head_center_x = (nose_tip.x + forehead.x) / 2
    head_center_y = (nose_tip.y + forehead.y) / 2
    
    # Add to history (keep last 10 frames for movement detection)
    head_history.append((head_center_x, head_center_y))
    if len(head_history) > 10:
        head_history.popleft()
    
    # Need at least 5 frames to detect movement
    if len(head_history) < 5:
        return None, 0.0
    
    # Calculate movement patterns
    recent_positions = list(head_history)
    
    # Calculate vertical movement (for nod detection)
    y_positions = [pos[1] for pos in recent_positions]
    y_range = max(y_positions) - min(y_positions)
    y_movement = abs(recent_positions[-1][1] - recent_positions[0][1])
    
    # Calculate horizontal movement (for rotate detection)
    x_positions = [pos[0] for pos in recent_positions]
    x_range = max(x_positions) - min(x_positions)
    x_movement = abs(recent_positions[-1][0] - recent_positions[0][0])
    
    # Thresholds for gesture detection
    nod_threshold = 0.03  # Vertical movement threshold
    rotate_threshold = 0.04  # Horizontal movement threshold
    
    # Detect head nod (Yes) - vertical movement dominates
    if y_range > nod_threshold and y_range > x_range * 1.5:
        # Check if there's an up-down pattern
        y_mean = sum(y_positions) / len(y_positions)
        y_variance = sum((y - y_mean) ** 2 for y in y_positions) / len(y_positions)
        if y_variance > 0.0001:  # Significant vertical variance
            confidence = min(90.0, (y_range / nod_threshold) * 30)
            return "head_nod", confidence
    
    # Detect head rotate (No) - horizontal movement dominates
    if x_range > rotate_threshold and x_range > y_range * 1.5:
        # Check if there's a left-right pattern
        x_mean = sum(x_positions) / len(x_positions)
        x_variance = sum((x - x_mean) ** 2 for x in x_positions) / len(x_positions)
        if x_variance > 0.0001:  # Significant horizontal variance
            confidence = min(90.0, (x_range / rotate_threshold) * 30)
            return "head_rotate", confidence
    
    return None, 0.0

def detect_listen_gesture(results):
    """
    Listen gesture:
    Blue index finger extended touching left ear.
    """
    if not results.left_hand_landmarks or not results.pose_landmarks:
        return False, 0.0

    ref_points = get_body_reference_points(results)
    if not ref_points:
        return False, 0.0

    left_hand = results.left_hand_landmarks.landmark
    pose = results.pose_landmarks.landmark

    ear_x, ear_y = ref_points["left_ear"]

    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    left_shoulder = pose[LEFT_SHOULDER]
    right_shoulder = pose[RIGHT_SHOULDER]

    shoulder_width = np.sqrt(
        (right_shoulder.x - left_shoulder.x) ** 2 +
        (right_shoulder.y - left_shoulder.y) ** 2
    )

    if shoulder_width < 0.05:
        return False, 0.0

    # Index extended, others folded
    index_extended = left_hand[8].y < left_hand[6].y
    others_folded = (left_hand[12].y > left_hand[10].y and
                     left_hand[16].y > left_hand[14].y and
                     left_hand[20].y > left_hand[18].y)

    if not (index_extended and others_folded):
        return False, 0.0

    index_tip = left_hand[8]

    dist = np.sqrt(
        (index_tip.x - ear_x) ** 2 +
        (index_tip.y - ear_y) ** 2
    )

    threshold = 0.10 * shoulder_width

    if dist < threshold:
        confidence = min(95.0, 75.0 + (20.0 * (1.0 - dist / threshold)))
        return True, confidence

    return False, 0.0

def detect_me_gesture(results):
    """
    Me gesture:
    Blue index extended touching upper_chest.
    """
    if not results.left_hand_landmarks or not results.pose_landmarks:
        return False, 0.0

    ref_points = get_body_reference_points(results)
    if not ref_points:
        return False, 0.0

    left_hand = results.left_hand_landmarks.landmark
    pose = results.pose_landmarks.landmark

    chest_x, chest_y = ref_points["upper_chest"]

    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    left_shoulder = pose[LEFT_SHOULDER]
    right_shoulder = pose[RIGHT_SHOULDER]

    shoulder_width = np.sqrt(
        (right_shoulder.x - left_shoulder.x) ** 2 +
        (right_shoulder.y - left_shoulder.y) ** 2
    )

    if shoulder_width < 0.05:
        return False, 0.0

    index_extended = left_hand[8].y < left_hand[6].y
    others_folded = (left_hand[12].y > left_hand[10].y and
                     left_hand[16].y > left_hand[14].y and
                     left_hand[20].y > left_hand[18].y)

    if not (index_extended and others_folded):
        return False, 0.0

    index_tip = left_hand[8]

    dist = np.sqrt(
        (index_tip.x - chest_x) ** 2 +
        (index_tip.y - chest_y) ** 2
    )

    threshold = 0.10 * shoulder_width

    if dist < threshold:
        confidence = min(95.0, 75.0 + (20.0 * (1.0 - dist / threshold)))
        return True, confidence

    return False, 0.0

def detect_gesture(results):
    """Detect specific gestures from MediaPipe results with all gestures"""
    # Check which hands are detected
    left_hand_detected = results.left_hand_landmarks is not None
    right_hand_detected = results.right_hand_landmarks is not None
    
    # First check for Namaste gesture (Prayer Hands) - highest priority
    namaste_detected, namaste_confidence = detect_namaste_gesture(results)
    if namaste_detected and namaste_confidence > 50.0:
        return "namaste", namaste_confidence
    
    # Check for hands intersection (Home) - high priority
    hands_intersect, intersect_confidence = detect_hands_intersection(results)
    if hands_intersect and intersect_confidence > 50.0:
        return "hands_intersect", intersect_confidence
    
    # Check for India gesture (Blue hand above shoulder + intersects face) - high priority
    india_detected, india_confidence = detect_india_gesture(results)
    if india_detected and india_confidence > 50.0:
        return "india", india_confidence
    
    # Check for Female gesture (Blue hand near nose) - high priority
    female_detected, female_confidence = detect_female_gesture(results)
    if female_detected and female_confidence > 50.0:
        return "female", female_confidence
    
    # Check for Male gesture (Blue hand near lips) - high priority
    male_detected, male_confidence = detect_male_gesture(results)
    if male_detected and male_confidence > 50.0:
        return "male", male_confidence
    
    # Check for Thank you gesture (Blue hand touching chin) - high priority
    thank_you_detected, thank_you_confidence = detect_thank_you_gesture(results)
    if thank_you_detected and thank_you_confidence > 50.0:
        return "thank_you", thank_you_confidence
    
    # Check for Sibling gesture (Middle finger touching same-side shoulder) - high priority
    sibling_detected, sibling_confidence = detect_sibling_gesture(results)
    if sibling_detected and sibling_confidence > 50.0:
        return "sibling", sibling_confidence
    
    # Check for Welcome gesture (Green hand touching opposite shoulder)
    welcome_detected, welcome_confidence = detect_welcome_gesture(results)
    if welcome_detected and welcome_confidence > 50.0:
        return "welcome", welcome_confidence


    # Check for Water gesture (Green hand inside mouth) - high priority
    water_detected, water_confidence = detect_water_gesture(results)
    if water_detected and water_confidence > 50.0:
        return "water", water_confidence
    
    # Note: Doctor gesture is handled separately in main loop with state tracking
    
    # Check for cheek gesture (has priority)
    cheek_detected, cheek_confidence = detect_cheek_gesture(results)
    if cheek_detected and cheek_confidence > 50.0:
        return "index_on_cheek", cheek_confidence
    
    # Check for both palms forward (has priority over single palm)
    both_palms, palms_confidence = detect_both_palms_forward(results)
    if both_palms and palms_confidence > 50.0:
        return "both_palms", palms_confidence
    
    if not left_hand_detected and not right_hand_detected:
        return None, 0.0
    
    left_thumb_up = False
    right_thumb_up = False
    left_thumb_down = False
    right_thumb_down = False
    left_palm_up = False
    right_palm_up = False
    
    # Process left hand
    if left_hand_detected:
        left_hand = results.left_hand_landmarks.landmark
        # Thumb up: thumb tip above IP and MCP
        left_thumb_up = left_hand[4].y < left_hand[3].y and left_hand[4].y < left_hand[2].y
        # Thumb down: thumb tip below IP and MCP
        left_thumb_down = left_hand[4].y > left_hand[3].y and left_hand[4].y > left_hand[2].y
        # Palm up: wrist below middle finger MCP
        left_palm_up = left_hand[0].y > left_hand[9].y
    
    # Process right hand
    if right_hand_detected:
        right_hand = results.right_hand_landmarks.landmark
        # Thumb up: thumb tip above IP and MCP
        right_thumb_up = right_hand[4].y < right_hand[3].y and right_hand[4].y < right_hand[2].y
        # Thumb down: thumb tip below IP and MCP
        right_thumb_down = right_hand[4].y > right_hand[3].y and right_hand[4].y > right_hand[2].y
        # Palm up: wrist below middle finger MCP
        right_palm_up = right_hand[0].y > right_hand[9].y
    
    # Gesture detection with priority
    # Check thumbs down first (has priority over thumbs up)
    if left_thumb_down or right_thumb_down:
        return "thumbs_down", 85.0  # "not agree"
    elif left_thumb_up and right_thumb_up:
        return "both_thumbs_up", 90.0  # "How are you?"
    elif left_thumb_up or right_thumb_up:
        return "one_thumb_up", 85.0  # "Okay"
    elif left_palm_up or right_palm_up:
        return "palm_up", 85.0  # "Hello"
    
    return None, 0.0

def extract_keypoints(results):
    """Extract keypoints from MediaPipe results"""
    pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*4)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    return np.concatenate([pose, lh, rh])

def draw_landmarks(image, results):
    """Draw MediaPipe landmarks on image"""
    # Draw pose landmarks
    mp_drawing.draw_landmarks(
        image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
        landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style())
    
    # Draw face landmarks (for cheek detection)
    mp_drawing.draw_landmarks(
        image, results.face_landmarks, mp_holistic.FACEMESH_CONTOURS,
        landmark_drawing_spec=mp_drawing.DrawingSpec(color=(255, 255, 0), thickness=1, circle_radius=1),
        connection_drawing_spec=mp_drawing.DrawingSpec(color=(255, 255, 0), thickness=1))
    
    # Draw left hand landmarks - BLUE color
    mp_drawing.draw_landmarks(
        image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
        landmark_drawing_spec=mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2),  # Blue (BGR)
        connection_drawing_spec=mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2))  # Blue (BGR)
    
    # Draw right hand landmarks - GREEN color
    mp_drawing.draw_landmarks(
        image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
        landmark_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),  # Green (BGR)
        connection_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2))  # Green (BGR)
    
   # Draw custom body reference points
    ref_points = get_body_reference_points(results)
    if ref_points:
        h, w = image.shape[:2]

        for name, (nx, ny) in ref_points.items():
            px, py = int(nx * w), int(ny * h)

            # 🔵 Special highlight for CHEST CENTER
            if name == "chest_center":
                # Bigger bright cyan dot
                cv2.circle(image, (px, py), 12, (255, 255, 0), -1)
                cv2.circle(image, (px, py), 14, (0, 0, 0), 2)  # outline
                cv2.putText(image, "CHEST",
                            (px - 20, py - 15),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (255, 255, 0), 2)
            else:
                # Regular body reference dots
                cv2.circle(image, (px, py), 6, (255, 0, 255), -1)
                cv2.putText(image, name,
                            (px + 8, py + 4),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.35, (0, 255, 255), 1)

    return image

GESTURE_DISPLAY_NAMES = {
    # -- MODE 1: WORDS ------------------------------------------------
    "namaste": "Prayer Hands (Namaste)",
    "hands_intersect": "Home",
    "india": "Blue Thumb Above Eyebrows + Hand Above Shoulder",
    "female": "Blue Hand Touching Nose",
    "male": "Blue Hand Touching Lips",
    "thank_you": "Blue Hand Touching Chin",
    "sibling": "Middle Finger Touch Same Shoulder",
    "doctor": "Blue Hand Touching Shoulder Width",
    "water": "Green Hand Inside Mouth",
    "my_name_is": "Right Hand Touching Left Forearm",
    "difficult": "Both Hands Fists - Boxing Stance",
    "both_thumbs_up": "Both Thumbs Up",
    "one_thumb_up": "One Thumb Up",
    "thumbs_down": "Thumbs Down",
    "palm_up": "Palm Up",
    "index_on_cheek": "Index on Right Cheek",
    "both_palms": "Both Palms Forward",
    "hungry": "Hungry",
    "sorry": "Blue Fist on Chest",
    "listen": "Blue Index on Ear",
    "me": "Blue Index on Upper Chest",
    "blind": "Green Index to Eye",
    "strong": "Blue Hand on Opposite Forearm",
    "head_nod": "Head Nod (Up / Down)",
    "head_rotate": "Head Rotate (Left / Right)",
    "welcome": "Welcome",
    # -- MODE 2: NUMBERS ---------------------------------------------
    "num_0": "Closed Fist",
    "num_1": "Index Finger Up Only",
    "num_2": "Index + Middle Up (V-Sign)",
    "num_3": "Index + Middle + Ring Up",
    "num_4": "Four Fingers Up  (No Thumb)",
    "num_5": "All Five Fingers Open",
    "num_6": "Thumb Only UP  (Thumbs Up)",
    "num_7": "Thumb + Index  (L-Shape)",
    "num_8": "Thumb + Index + Middle Up",
    "num_9": "OK Sign  -  Thumb + Index Pinch",
    # -- MODE 3: ALPHABETS -------------------------------------------
    "alpha_A": "Fist  -  Thumb to the Side",
    "alpha_B": "Four Fingers Up  -  Thumb Folded",
    "alpha_C": "Curved Fingers  (C-Shape)",
    "alpha_D": "Index Up  +  Thumb Pinching Middle",
    "alpha_E": "All Fingers Curled Down",
    "alpha_F": "Thumb + Index Pinching  -  Rest Extended",
    "alpha_G": "Index Pointing Sideways  +  Thumb Out",
    "alpha_H": "Index + Middle Extended Sideways",
    "alpha_I": "Pinky Only Extended",
    "alpha_J": "Pinky Extended  (+ Draw J)",
    "alpha_K": "Index + Middle Up  +  Thumb Up",
    "alpha_L": "Thumb + Index  (L-Shape)",
    "alpha_M": "Three Fingers Over Thumb",
    "alpha_N": "Two Fingers Over Thumb",
    "alpha_O": "All Fingers Form O Shape",
    "alpha_P": "Index + Thumb Pointing Down",
    "alpha_Q": "Index + Thumb Down",
    "alpha_R": "Index + Middle Crossed",
    "alpha_S": "Fist  -  Thumb Over Fingers",
    "alpha_T": "Thumb Between Index + Middle",
    "alpha_U": "Index + Middle Up Together (Close)",
    "alpha_V": "Index + Middle Spread  (V-Sign)",
    "alpha_W": "Index + Middle + Ring Spread",
    "alpha_X": "Index Finger Hooked",
    "alpha_Y": "Thumb + Pinky Extended  (Shaka)",
    "alpha_Z": "Index Traces Z  (Draw in Air)",
}

# Gestures that must be held longer than the default before they are accepted.
GESTURE_HOLD_TIMES = {"namaste": 0.4, "water": 0.8}


def required_hold_time(gesture, default=0.3):
    """Seconds a gesture must stay stable before it is recognised."""
    return GESTURE_HOLD_TIMES.get(gesture, default)


def confidence_color(confidence):
    """Green / cyan / orange depending on how confident the recognition is."""
    if confidence >= 80.0:
        return (0, 255, 0)
    if confidence >= 60.0:
        return (0, 255, 255)
    return (255, 165, 0)


def _fit_scale(text, max_width, base_scale, thickness, min_scale=0.4):
    """Largest font scale (<= base_scale) at which text fits max_width."""
    scale = base_scale
    while scale > min_scale:
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        if tw <= max_width:
            break
        scale -= 0.05
    return scale


def draw_recognition_caption(image, english, confidence, language="bn"):
    """
    Bottom caption bar showing the recognised sign in English and in the
    chosen Indian language. Drawn only while there is something to show.
    """
    if not english:
        return image

    h, w = image.shape[:2]
    translated = translation_for(english, language)
    roman = "" if language == "hi" else roman_bengali_for(english)
    tag = "HI" if language == "hi" else "BN"
    accent = confidence_color(confidence)

    x0, x1 = 20, w - 20
    y1 = h - 14
    y0 = y1 - (132 if (translated or roman) else 96)

    # Panel
    overlay = image.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (18, 18, 32), -1)
    cv2.addWeighted(overlay, 0.82, image, 0.18, 0, image)
    cv2.rectangle(image, (x0, y0), (x1, y1), accent, 2)
    cv2.rectangle(image, (x0, y0), (x0 + 7, y1), accent, -1)

    text_x = x0 + 66
    max_text_w = x1 - text_x - 20

    # Header row: label on the left, confidence on the right
    cv2.putText(image, "RECOGNIZED", (x0 + 22, y0 + 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 170, 185), 1)
    if confidence > 0:
        conf_text = f"{confidence:.1f}%"
        (cw, _), _ = cv2.getTextSize(conf_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.putText(image, conf_text, (x1 - 20 - cw, y0 + 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, accent, 2)

    # English line
    eng_y = y0 + 70
    eng_scale = _fit_scale(english, max_text_w, 1.0, 2)
    cv2.putText(image, "EN", (x0 + 22, eng_y - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 165), 1)
    cv2.putText(image, english, (text_x + 2, eng_y + 2),
                cv2.FONT_HERSHEY_SIMPLEX, eng_scale, (0, 0, 0), 4)
    cv2.putText(image, english, (text_x, eng_y),
                cv2.FONT_HERSHEY_SIMPLEX, eng_scale, accent, 2)

    # Translated line
    if translated or roman:
        line_y = y0 + 114
        cv2.putText(image, tag, (x0 + 22, line_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 165), 1)
        size = 38
        while size > 22 and bengali_text_width(translated, roman, size) > max_text_w:
            size -= 2
        draw_bengali_text(image, translated, roman, text_x, line_y, size=size,
                          color=(255, 255, 255))
    return image


def draw_prediction_info(image, buffer_active, buffer_remaining, current_word, confidence,
                         gesture_detected, gesture_stable_time, gesture_confidence=0, mode=1,
                         language="bn"):
    """Draw the header panel, live status and the bilingual recognition caption."""
    h, w = image.shape[:2]

    # Header + status panel
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (w, 85), (20, 20, 40), -1)
    cv2.rectangle(overlay, (0, 85), (w, 232), (10, 10, 20), -1)
    cv2.addWeighted(overlay, 0.75, image, 0.25, 0, image)

    # Title - "INDIAN SIGN LANGUAGE" with one colour per word
    words = ["INDIAN", "SIGN", "LANGUAGE"]
    colors = [(0, 165, 255), (255, 255, 255), (0, 255, 0)]
    font_scale, font_thickness = 1.0, 3
    cv2.putText(image, "INDIAN SIGN LANGUAGE", (12, 37),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 4)
    current_x = 10
    for word, color in zip(words, colors):
        (text_width, _), _ = cv2.getTextSize(
            word, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
        cv2.putText(image, word, (current_x, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, font_thickness)
        current_x += text_width + 15

    banner = "Real-Time Gesture Recognition  |  English + " + \
             ("Hindi" if language == "hi" else "Bangla")
    cv2.putText(image, banner, (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    # Status line
    cv2.putText(image, "Status:", (10, 112),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    (status_label_w, _), _ = cv2.getTextSize("Status:", cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    if buffer_active:
        cv2.putText(image, "Preparing...", (18 + status_label_w, 112),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    else:
        cv2.putText(image, "ACTIVE", (18 + status_label_w, 112),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Gesture currently being held
    if not buffer_active and gesture_detected:
        gesture_name = GESTURE_DISPLAY_NAMES.get(gesture_detected, gesture_detected)
        cv2.putText(image, "Detecting:", (10, 145),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
        name_scale = _fit_scale(gesture_name, w - 30, 0.65, 2)
        cv2.putText(image, gesture_name, (10, 168),
                    cv2.FONT_HERSHEY_SIMPLEX, name_scale, (0, 255, 255), 2)
        if gesture_confidence > 0:
            cv2.putText(image, "Confidence:", (10, 194),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
            (label_w, _), _ = cv2.getTextSize("Confidence:", cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.putText(image, f"{gesture_confidence:.1f}%", (18 + label_w, 194),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2)

    # Buffer countdown / hold progress
    if buffer_active:
        cv2.putText(image, f"Buffer: {buffer_remaining:.1f}s", (10, 220),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    elif gesture_detected:
        hold = required_hold_time(gesture_detected)
        stability_pct = int(min(gesture_stable_time / hold, 1.0) * 100)
        cv2.putText(image, f"Hold: {stability_pct}%", (10, 220),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        bar_x, bar_y, bar_w = 100, 212, 160
        cv2.rectangle(image, (bar_x, bar_y), (bar_x + bar_w, bar_y + 10), (70, 70, 90), 1)
        filled = int(bar_w * stability_pct / 100)
        if filled > 0:
            cv2.rectangle(image, (bar_x, bar_y), (bar_x + filled, bar_y + 10),
                          (0, 255, 180), -1)
    else:
        cv2.putText(image, "Show a sign to the camera", (10, 220),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

    # Bilingual result caption at the bottom
    if current_word and confidence > 0:
        image = draw_recognition_caption(image, current_word, confidence, language)

    return image


# ============================================================
# ISL NUMBER DETECTION (Mode 2)
# ============================================================

def get_finger_states(hand):
    """
    Returns a dict of which fingers are extended.
    Keys: 'thumb', 'index', 'middle', 'ring', 'pinky'
    Values: True (extended) / False (folded)

    THUMB uses distance-based detection because the thumb moves
    SIDEWAYS (not up/down), so y-comparison is unreliable and causes
    the thumb to always appear "extended" even in a fist.

    Other fingers use tip.y < pip.y (tip higher = extended).
    """
    states = {}

    # ── Thumb (landmark 4 = tip, landmark 5 = index MCP as reference) ──
    # When thumb is folded into fist: tip is close to index base (lm 5)
    # When thumb is extended (up/out): tip is far from index base
    dx = hand[4].x - hand[5].x
    dy = hand[4].y - hand[5].y
    thumb_dist = (dx ** 2 + dy ** 2) ** 0.5
    THUMB_EXTENDED_THRESH = 0.10   # tune if needed (0.08–0.12 is typical)
    states['thumb'] = thumb_dist >= THUMB_EXTENDED_THRESH

    # ── Four fingers: tip above PIP = extended ──────────────────────────
    states['index']  = hand[8].y  < hand[6].y
    states['middle'] = hand[12].y < hand[10].y
    states['ring']   = hand[16].y < hand[14].y
    states['pinky']  = hand[20].y < hand[18].y

    return states


def count_extended_fingers(states):
    return sum(1 for v in states.values() if v)


def detect_isl_number(results):
    """
    Detect ISL numbers 0-9 from hand landmarks.
    Returns (label, confidence) or (None, 0.0)

    ISL Number hand shapes (from reference image):
      1  - Index finger up only
      2  - Index + Middle up (V-sign / peace)
      3  - Index + Middle + Ring up
      4  - Index + Middle + Ring + Pinky up (no thumb)
      5  - All 5 fingers open (open palm)
      6  - Thumb ONLY up (Thumbs up gesture, rest folded)
      7  - Thumb + Index extended (L-shape, NOT pinching)
      8  - Thumb + Index + Middle up
      9  - OK sign: Thumb + Index tips TOUCHING (pinch), rest folded
      0  - Closed fist (all fingers down)
    """
    hand_lm = None
    if results.right_hand_landmarks:
        hand_lm = results.right_hand_landmarks.landmark
    elif results.left_hand_landmarks:
        hand_lm = results.left_hand_landmarks.landmark

    if hand_lm is None:
        return None, 0.0

    s = get_finger_states(hand_lm)

    # Distance between thumb tip (4) and index tip (8)
    def dist(a, b):
        return np.sqrt((hand_lm[a].x - hand_lm[b].x)**2 +
                       (hand_lm[a].y - hand_lm[b].y)**2)

    thumb_index_dist = dist(4, 8)
    PINCH_THRESH = 0.06  # threshold for thumb+index touching (OK sign)

    # Priority order matters: check 9 FIRST before 7/8 since all involve thumb+index

    # --- 9: OK sign - thumb+index PINCHING (touching), rest folded ---
    if (thumb_index_dist < PINCH_THRESH and
            not s['middle'] and not s['ring'] and not s['pinky']):
        return "9", 88.0

    # --- 5: All 5 fingers open ---
    if s['thumb'] and s['index'] and s['middle'] and s['ring'] and s['pinky']:
        return "5", 85.0

    # --- 8: Thumb + Index + Middle up ---
    if s['thumb'] and s['index'] and s['middle'] and not s['ring'] and not s['pinky']:
        return "8", 85.0

    # --- 7: Thumb + Index (L-shape), not pinching ---
    if s['thumb'] and s['index'] and not s['middle'] and not s['ring'] and not s['pinky']:
        return "7", 85.0

    # --- 6: Thumb ONLY up (thumbs up) ---
    if s['thumb'] and not s['index'] and not s['middle'] and not s['ring'] and not s['pinky']:
        return "6", 85.0

    # --- 4: Index + Middle + Ring + Pinky (no thumb) ---
    if not s['thumb'] and s['index'] and s['middle'] and s['ring'] and s['pinky']:
        return "4", 85.0

    # --- 3: Index + Middle + Ring ---
    if not s['thumb'] and s['index'] and s['middle'] and s['ring'] and not s['pinky']:
        return "3", 85.0

    # --- 2: Index + Middle (V-sign) ---
    if not s['thumb'] and s['index'] and s['middle'] and not s['ring'] and not s['pinky']:
        return "2", 85.0

    # --- 1: Index only ---
    if not s['thumb'] and s['index'] and not s['middle'] and not s['ring'] and not s['pinky']:
        return "1", 85.0

    # --- 0: Closed fist ---
    if not s['thumb'] and not s['index'] and not s['middle'] and not s['ring'] and not s['pinky']:
        return "0", 85.0

    return None, 0.0


# ============================================================
# ISL ALPHABET DETECTION (Mode 3)
# ============================================================

def detect_isl_alphabet(results):
    """
    Detect ISL alphabets A-Z using hand landmark analysis.
    Returns (label, confidence) or (None, 0.0)

    ISL hand shapes (from reference images):
      A - Fist, thumb visible to the side
      B - Four fingers up straight, thumb folded in
      C - C-curve (fingers curved, thumb out)
      D - Index up + thumb pinching toward middle (O ring)
      E - All fingers curled/bent, thumb tucked
      F - Thumb+Index pinching, Middle+Ring+Pinky extended up
      G - Index pointing SIDEWAYS + thumb out (gun shape)
      H - Index+Middle pointing SIDEWAYS together
      I - Pinky only extended
      J - Pinky only (static; J has motion component)
      K - Index+Middle up, thumb between/out
      L - Index up + Thumb out (L-shape, index pointing UP)
      M - Three fingers curled over thumb (fist variant)
      N - Two fingers curled over thumb (fist variant)
      O - All fingers form O circle with thumb
      P - Index+Middle pointing DOWN + thumb out (hand tilted)
      Q - Thumb+Index both pointing DOWN
      R - Index+Middle crossed (very close together)
      S - Fist with thumb laid ACROSS fingers
      T - Thumb tucked between index and middle
      U - Index+Middle up CLOSE together (parallel)
      V - Index+Middle up SPREAD apart (V/peace)
      W - Index+Middle+Ring spread up
      X - Index finger HOOKED (PIP raised, tip bent back)
      Y - Thumb+Pinky extended (shaka)
      Z - Index up (static; Z has tracing motion)
    """
    hand_lm = None
    if results.right_hand_landmarks:
        hand_lm = results.right_hand_landmarks.landmark
    elif results.left_hand_landmarks:
        hand_lm = results.left_hand_landmarks.landmark
    if hand_lm is None:
        return None, 0.0

    s = get_finger_states(hand_lm)

    # ── Distance helper ────────────────────────────────────────────────
    def dist(a, b):
        return np.sqrt((hand_lm[a].x - hand_lm[b].x)**2 +
                       (hand_lm[a].y - hand_lm[b].y)**2)

    # Key distances
    d_thumb_index  = dist(4, 8)   # thumb tip ↔ index tip
    d_thumb_middle = dist(4, 12)  # thumb tip ↔ middle tip
    d_index_middle = dist(8, 12)  # index tip ↔ middle tip
    d_thumb_pip6   = dist(4, 6)   # thumb tip ↔ index PIP (T detection)
    d_thumb_mcp9   = dist(4, 9)   # thumb tip ↔ middle MCP (S detection)

    PINCH  = 0.055  # fingertips touching
    CLOSE  = 0.065  # fingers very close
    SPREAD = 0.080  # fingers spread

    # ── Orientation signals ────────────────────────────────────────────
    i_dy = hand_lm[5].y  - hand_lm[8].y   # +ve = tip above MCP = pointing UP
    i_dx = abs(hand_lm[8].x - hand_lm[5].x)
    index_up   = i_dy > 0.05 and i_dy > i_dx
    index_side = i_dx > 0.04 and i_dx >= i_dy
    index_down = hand_lm[8].y > hand_lm[5].y + 0.03

    m_dy = hand_lm[9].y - hand_lm[12].y
    middle_up = m_dy > 0.04

    # Hand tilt: wrist ABOVE middle MCP = hand pointing downward
    hand_tilted = hand_lm[0].y < hand_lm[9].y - 0.02

    # ── Hook / curl signals ────────────────────────────────────────────
    def hooked(tip, pip, mcp):
        pip_raised = hand_lm[pip].y < hand_lm[mcp].y - 0.008
        tip_bent   = hand_lm[tip].y > hand_lm[pip].y - 0.005
        return pip_raised and tip_bent

    index_hooked = hooked(8, 6, 5)

    def semi_curl(tip, pip, mcp):
        return (hand_lm[pip].y < hand_lm[mcp].y - 0.005 and
                hand_lm[tip].y > hand_lm[pip].y - 0.025)

    # ── Folded-all shortcut ────────────────────────────────────────────
    all4_folded = (not s['index'] and not s['middle'] and
                   not s['ring'] and not s['pinky'])

    # ════════════════════════════════════════════════════════════════════
    #  DETECTION — most specific signatures first
    # ════════════════════════════════════════════════════════════════════

    # F: Thumb+Index PINCH + Middle+Ring+Pinky UP
    if d_thumb_index < PINCH and s['middle'] and s['ring'] and s['pinky']:
        return "F", 92.0

    # O: All 4 folded + thumb tip close to index tip
    if all4_folded and not s['thumb'] and d_thumb_index < PINCH * 2.2:
        return "O", 88.0

    # Y: Thumb + Pinky (shaka)
    if s['thumb'] and not s['index'] and not s['middle'] and not s['ring'] and s['pinky']:
        return "Y", 95.0

    # I / J: Pinky only
    if not s['thumb'] and not s['index'] and not s['middle'] and not s['ring'] and s['pinky']:
        return "I", 92.0

    # B: Four fingers up, thumb folded
    if not s['thumb'] and s['index'] and s['middle'] and s['ring'] and s['pinky']:
        return "B", 92.0

    # W: Index + Middle + Ring up
    if not s['thumb'] and s['index'] and s['middle'] and s['ring'] and not s['pinky']:
        return "W", 90.0

    # Index + Middle up only → U / V / H / R
    if not s['thumb'] and s['index'] and s['middle'] and not s['ring'] and not s['pinky']:
        if d_index_middle < CLOSE * 0.70:
            return "R", 84.0        # very close / crossing = R
        if not index_up:
            return "H", 82.0        # pointing sideways = H
        if d_index_middle > SPREAD:
            return "V", 90.0        # spread + upright = V
        return "U", 90.0            # close + upright = U

    # K: Thumb + Index + Middle up
    if s['thumb'] and s['index'] and s['middle'] and not s['ring'] and not s['pinky']:
        return "K", 88.0

    # Thumb + Index only → L or G
    if s['thumb'] and s['index'] and not s['middle'] and not s['ring'] and not s['pinky']:
        if index_up:
            return "L", 90.0        # index pointing UP = L
        return "G", 85.0            # index pointing SIDEWAYS = G

    # Index only → D / Z / Q
    if not s['thumb'] and s['index'] and not s['middle'] and not s['ring'] and not s['pinky']:
        if index_down:
            return "Q", 80.0        # index pointing DOWN = Q
        if d_thumb_middle < PINCH * 2.8:
            return "D", 87.0        # thumb near middle finger = D
        return "Z", 75.0            # plain index up = Z

    # Thumb only → P (tilted) or A (upright)
    if s['thumb'] and not s['index'] and not s['middle'] and not s['ring'] and not s['pinky']:
        if hand_tilted:
            return "P", 82.0
        return "A", 82.0

    # X: Hooked index
    if not s['thumb'] and index_hooked and not s['middle'] and not s['ring'] and not s['pinky']:
        return "X", 84.0

    # C: Thumb out + index semi-curled
    if s['thumb'] and semi_curl(8, 6, 5) and not s['middle'] and not s['ring'] and not s['pinky']:
        return "C", 78.0

    # All 4 folded → S / T / E (covers M and N too)
    if all4_folded:
        if s['thumb']:
            return "A", 78.0
        if d_thumb_pip6 < 0.06:
            return "T", 82.0        # thumb near index PIP = T
        if d_thumb_mcp9 < 0.11 and hand_lm[4].y < hand_lm[8].y:
            return "S", 82.0        # thumb across top of fist = S
        return "E", 75.0            # fingers bent, thumb tucked = E

    # Open palm → skip
    if s['thumb'] and s['index'] and s['middle'] and s['ring'] and s['pinky']:
        return None, 0.0

    return None, 0.0


# ============================================================
# MODE-AWARE MAIN LOOP
# ============================================================

def select_speech_language_live(cap, ready):
    """
    Ask which language the recognised signs should be spoken in.
      7 = English    8 = Bengali    9 = Hindi    Q = quit
    `ready` maps a language code to whether its clips are available.
    Returns 'en', 'bn' or 'hi'. ISL_SPEAK=en|bn|hi skips the question.
    """
    preset = (os.environ.get("ISL_SPEAK") or "").strip().lower()
    for code, names in (("en", ("en", "english")),
                        ("bn", ("bn", "bengali", "bangla")),
                        ("hi", ("hi", "hindi"))):
        if preset in names:
            return code

    WINDOW = 'ISL Recognition - Select Voice'
    create_fitted_window(WINDOW)
    fitted = False

    CARDS = [
        {
            "key": "7", "code": "en", "title": "ENGLISH", "native": "",
            "desc": ["Speak every", "recognised sign", "in English", "", "Windows SAPI voice"],
            "color": (0, 200, 255), "bg": (20, 60, 80),
            "ready": True,
        },
        {
            "key": "8", "code": "bn", "title": "BANGLA", "native": "বাংলা",
            "desc": ["Speak every", "recognised sign", "in Bengali", "", "Neural voice clips"],
            "color": (120, 255, 120), "bg": (20, 60, 35),
            "ready": bool(ready.get("bn")),
        },
        {
            "key": "9", "code": "hi", "title": "HINDI", "native": "हिन्दी",
            "desc": ["Speak every", "recognised sign", "in Hindi", "", "Neural voice clips"],
            "color": (255, 150, 80), "bg": (55, 35, 20),
            "ready": bool(ready.get("hi")),
        },
    ]

    while True:
        ret, frame = cap.read()
        if not ret:
            return "en"

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (10, 10, 20), -1)
        cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

        # Title bar
        cv2.rectangle(frame, (0, 0), (w, 90), (15, 15, 30), -1)
        for xi in range(w):
            ratio = xi / w
            cv2.line(frame, (xi, 88), (xi, 90),
                     (int(255 - ratio * 100), int(150 + ratio * 50), 0), 1)

        title = "CHOOSE THE VOICE LANGUAGE"
        (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 3)
        tx = (w - tw) // 2
        cv2.putText(frame, title, (tx + 2, 47), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
        cv2.putText(frame, title, (tx, 47), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)

        sub_text = "The chosen language is also shown on screen  |  Press Q to quit"
        (sw, _), _ = cv2.getTextSize(sub_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.putText(frame, sub_text, ((w - sw) // 2, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 150, 150), 1)

        # Cards
        count = len(CARDS)
        card_w = int(w * 0.27)
        card_h = int(h * 0.58)
        gap = (w - count * card_w) // (count + 1)
        card_top = int(h * 0.19)

        for i, card in enumerate(CARDS):
            cx0 = gap + i * (card_w + gap)
            cy0 = card_top
            cx1, cy1 = cx0 + card_w, cy0 + card_h
            color = card["color"] if card["ready"] else (110, 110, 110)

            card_overlay = frame.copy()
            cv2.rectangle(card_overlay, (cx0, cy0), (cx1, cy1), card["bg"], -1)
            cv2.addWeighted(card_overlay, 0.85, frame, 0.15, 0, frame)
            cv2.rectangle(frame, (cx0 - 2, cy0 - 2), (cx1 + 2, cy1 + 2), color, 2)
            cv2.rectangle(frame, (cx0, cy0), (cx1, cy0 + 58), color, -1)

            badge_x, badge_y = cx0 + 14, cy0 + 44
            cv2.putText(frame, card["key"], (badge_x, badge_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 5)
            cv2.putText(frame, card["key"], (badge_x, badge_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
            cv2.putText(frame, card["title"], (badge_x + 46, badge_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(frame, card["title"], (badge_x + 46, badge_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            line_y = cy0 + 112
            if card["native"]:
                draw_bengali_text(frame, card["native"], "Bangla", cx0 + 16, line_y,
                                  size=42, color=color)
                line_y += 48
            for text_line in card["desc"]:
                if text_line and line_y + 20 < cy1 - 44:
                    cv2.putText(frame, text_line, (cx0 + 16, line_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)
                line_y += 30

            hint = (f"Press  {card['key']}  to select" if card["ready"]
                    else "Run generate-speech-audio.py")
            (hw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (cx0, cy1 - 38), (cx1, cy1), (30, 30, 50), -1)
            cv2.putText(frame, hint, (cx0 + (card_w - hw) // 2, cy1 - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        show_frame(WINDOW, frame)
        key = cv2.waitKey(1) & 0xFF

        if not fitted:
            create_fitted_window(WINDOW)
            fitted = True

        for card in CARDS:
            if key == ord(card["key"]):
                if card["ready"]:
                    cv2.destroyWindow(WINDOW)
                    return card["code"]
        if key == ord('q') or key == 27:
            cv2.destroyAllWindows()
            raise SystemExit(0)


def select_mode_live(cap):
    """
    Show a beautiful full-screen OpenCV mode selection UI on top of the live
    camera feed. Returns chosen mode integer (1, 2 or 3).
    Press  1 / 2 / 3  to select.  Press Q to quit.
    """
    WINDOW = 'ISL Recognition - Select Mode'
    create_fitted_window(WINDOW)
    fitted = False

    # Card definitions -------------------------------------------------------
    MODES = [
        {
            "key": "1",
            "title": "WORDS",
            "icon": "[W]",
            "desc": ["Namaste", "Hello", "Thank You",
                     "Male / Female", "I am Indian ..."],
            "color": (0, 200, 255),       # Cyan-orange (BGR)
            "bg":    (20, 60, 80),
        },
        {
            "key": "2",
            "title": "NUMBERS",
            "icon": "[N]",
            "desc": ["0 - 9",
                     "Finger-position",
                     "based detection",
                     "Rule-based ISL",
                     "number signs"],
            "color": (0, 180, 255),       # Orange (BGR)
            "bg":    (20, 50, 70),
        },
        {
            "key": "3",
            "title": "ALPHABETS",
            "icon": "[A]",
            "desc": ["A - Z",
                     "Finger-position",
                     "based detection",
                     "Rule-based ISL",
                     "alphabet signs"],
            "color": (255, 80, 200),      # Purple (BGR)
            "bg":    (50, 20, 60),
        },
    ]

    while True:
        ret, frame = cap.read()
        if not ret:
            return 1

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        # === Dark overlay on camera feed ====================================
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (10, 10, 20), -1)
        cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

        # === Top title bar ==================================================
        cv2.rectangle(frame, (0, 0), (w, 90), (15, 15, 30), -1)
        # Gradient accent line
        for xi in range(w):
            ratio = xi / w
            r = int(0   + ratio * 0)
            g = int(150 + ratio * 50)
            b = int(255 - ratio * 100)
            cv2.line(frame, (xi, 88), (xi, 90), (b, g, r), 1)

        # Main heading
        title = "INDIAN SIGN LANGUAGE RECOGNITION"
        (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 3)
        tx = (w - tw) // 2
        cv2.putText(frame, title, (tx+2, 47), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (0, 0, 0), 5)
        words_c = [("INDIAN", (0,165,255)), ("SIGN", (255,255,255)),
                   ("LANGUAGE", (0,255,120)), ("RECOGNITION", (200,200,200))]
        cx = tx
        for word, col in words_c:
            cv2.putText(frame, word, (cx, 47),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 3)
            (ww, _), _ = cv2.getTextSize(word+" ", cv2.FONT_HERSHEY_SIMPLEX, 1.0, 3)
            cx += ww

        sub = "Select a mode to begin  |  Press Q to quit"
        (sw, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.putText(frame, sub, ((w-sw)//2, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 150, 150), 1)

        # === Mode cards =====================================================
        num_cards   = len(MODES)
        card_w      = int(w * 0.27)
        card_h      = int(h * 0.60)
        gap         = (w - num_cards * card_w) // (num_cards + 1)
        card_top    = int(h * 0.18)

        for i, m in enumerate(MODES):
            cx0 = gap + i * (card_w + gap)
            cy0 = card_top
            cx1 = cx0 + card_w
            cy1 = cy0 + card_h
            color = m["color"]
            bg    = m["bg"]

            # Card background
            card_overlay = frame.copy()
            cv2.rectangle(card_overlay, (cx0, cy0), (cx1, cy1), bg, -1)
            cv2.addWeighted(card_overlay, 0.85, frame, 0.15, 0, frame)

            # Card border glow
            cv2.rectangle(frame, (cx0-2, cy0-2), (cx1+2, cy1+2), color, 2)
            # Inner thin border
            cv2.rectangle(frame, (cx0, cy0), (cx1, cy1), (40, 40, 60), 1)

            # Header band
            cv2.rectangle(frame, (cx0, cy0), (cx1, cy0+55), color, -1)

            # Key badge (large)
            badge_x = cx0 + 12
            badge_y = cy0 + 42
            cv2.putText(frame, m["key"],
                        (badge_x, badge_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0,0,0), 5)
            cv2.putText(frame, m["key"],
                        (badge_x, badge_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255,255,255), 3)

            # Mode title next to key
            cv2.putText(frame, m["title"],
                        (badge_x + 42, badge_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,0,0), 4)
            cv2.putText(frame, m["title"],
                        (badge_x + 42, badge_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255,255,255), 2)

            # Description lines
            for j, line in enumerate(m["desc"]):
                ly = cy0 + 80 + j * 32
                if ly + 20 < cy1:
                    cv2.putText(frame, line,
                                (cx0 + 14, ly),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                                (200, 200, 200), 1)

            # Bottom "Press X" hint
            hint = f"Press  {m['key']}  to select"
            (hw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            hx = cx0 + (card_w - hw) // 2
            # hint background strip
            cv2.rectangle(frame, (cx0, cy1-38), (cx1, cy1), (30,30,50), -1)
            cv2.putText(frame, hint, (hx, cy1-14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        show_frame(WINDOW, frame)

        key = cv2.waitKey(1) & 0xFF

        if not fitted:
            create_fitted_window(WINDOW)
            fitted = True
        if key == ord('1'):
            cv2.destroyWindow(WINDOW)
            return 1
        elif key == ord('2'):
            cv2.destroyWindow(WINDOW)
            return 2
        elif key == ord('3'):
            cv2.destroyWindow(WINDOW)
            return 3
        elif key == ord('q') or key == 27:   # Q or ESC
            cv2.destroyAllWindows()
            raise SystemExit(0)


def draw_mode_banner(image, mode):
    """Draw a pill-shaped active mode badge in the top-right corner."""
    h, w = image.shape[:2]
    mode_labels = {1: "MODE 1  WORDS", 2: "MODE 2  NUMBERS", 3: "MODE 3  ALPHABETS"}
    mode_colors = {1: (0, 200, 255), 2: (0, 180, 255), 3: (255, 80, 200)}
    label = mode_labels.get(mode, "")
    color = mode_colors.get(mode, (255, 255, 255))
    font, fscale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.60, 2
    (tw, th), _ = cv2.getTextSize(label, font, fscale, thick)
    pad_x, pad_y = 12, 6
    rx0 = w - tw - 2*pad_x - 8
    ry0 = 8
    rx1 = w - 8
    ry1 = ry0 + th + 2*pad_y
    # Filled pill background
    bg_overlay = image.copy()
    cv2.rectangle(bg_overlay, (rx0, ry0), (rx1, ry1), (20, 20, 40), -1)
    cv2.addWeighted(bg_overlay, 0.75, image, 0.25, 0, image)
    # Colored border
    cv2.rectangle(image, (rx0, ry0), (rx1, ry1), color, 2)
    # Label
    tx = rx0 + pad_x
    ty = ry1 - pad_y
    cv2.putText(image, label, (tx+1, ty+1), font, fscale, (0,0,0), thick+1)
    cv2.putText(image, label, (tx, ty), font, fscale, color, thick)
    # Dot accent
    dot_x = rx0 + 6
    dot_y = (ry0 + ry1) // 2
    cv2.circle(image, (dot_x, dot_y), 4, color, -1)
    return image


# Mode 1 detectors, in priority order. The head gesture and the generic
# detect_gesture() fallback are handled separately in detect_word_gesture().
MODE1_DETECTORS = (
    ("my_name_is", detect_my_name_is),
    ("difficult", detect_difficult_gesture),
    ("blind", detect_blind_gesture),
    ("strong", detect_strong_gesture),
    ("sorry", detect_sorry_gesture),
    ("listen", detect_listen_gesture),
    ("me", detect_me_gesture),
    ("hungry", detect_hungry_gesture),
    ("doctor", detect_doctor_gesture),
)

DETECTION_THRESHOLD = 50.0


def detect_word_gesture(results, head_history):
    """Run the Mode 1 word detectors in priority order -> (gesture, confidence)."""
    head_gesture, head_conf = detect_head_gesture(results, head_history)
    if head_gesture and head_conf > DETECTION_THRESHOLD:
        return head_gesture, head_conf

    for name, detector in MODE1_DETECTORS:
        detected, conf = detector(results)
        if detected and conf > DETECTION_THRESHOLD:
            return name, conf

    return detect_gesture(results)


def main():
    if "--list-cameras" in sys.argv:
        print_camera_report()
        return

    print("=" * 70)
    print("  INDIAN SIGN LANGUAGE RECOGNITION SYSTEM")
    print("  Output: English + Bangla")
    print("=" * 70)

    mode_names = {1: "Words", 2: "Numbers", 3: "Alphabets"}

    # ---- Camera: external camera only, never the laptop camera ----
    print("\nLooking for the external camera...")
    cap, cam_name = open_external_camera()
    if cap is None:
        print("\nERROR: No external camera available.")
        print("  - Plug in the USB camera and make sure no other app is using it.")
        print("  - Pick a specific camera with:  $env:ISL_CAMERA_NAME=\"ZEB\"")
        print("  - Or by index with:              $env:ISL_CAMERA_INDEX=\"1\"")
        print("  - List what was detected with:   python realtime-detection.py --list-cameras")
        print("  (The built-in laptop camera stays disabled unless you set "
              "ISL_ALLOW_BUILTIN_CAMERA=1.)")
        return

    holistic = None
    speech = None

    try:
        # ---- VOICE LANGUAGE, then MODE (both chosen in the OpenCV window) ----
        clip_libraries = {"bn": SpeechClips("bn"), "hi": SpeechClips("hi")}
        ready = {code: library.available for code, library in clip_libraries.items()}
        speech_language = select_speech_language_live(cap, ready)
        print(f"\n  [VOICE] Speaking in {LANGUAGE_NAMES.get(speech_language, speech_language)}")

        mode = select_mode_live(cap)
        print(f"  [MODE] Mode {mode} selected: {mode_names[mode]}")
        print("=" * 70)

        speech = SpeechWorker(rate=170, language=speech_language, clips=clip_libraries)
        # The caption shows English plus the chosen language (Bengali by default).
        caption_language = speech_language if speech_language in ("bn", "hi") else "bn"

        # ---- Gesture map for Mode 1 (Words) ----
        gesture_map = {
            "namaste": "Namaste",
            "hands_intersect": "I want to go home",
            "india": "I am Indian",
            "female": "Female",
            "sorry": "Sorry",
            "listen": "Listen / Hear it",
            "me": "Me",
            "hungry": "Hungry",
            "male": "Male",
            "thank_you": "Thank you",
            "sibling": "Sibling",
            "welcome": "Welcome",
            "doctor": "I want Doctor",
            "water": "i want water",
            "my_name_is": "My name is",
            "blind": "Blind",
            "strong": "Strong",
            "difficult": "Difficult",
            "both_thumbs_up": "are you okay ?",
            "one_thumb_up": "Okay",
            "thumbs_down": "not agree",
            "palm_up": "Hello",
            "index_on_cheek": "Blind",
            "both_palms": "Big",
            "head_nod": "Yes",
            "head_rotate": "No",
        }

        if mode == 1:
            print("\nMode 1 - Word Gestures (English / Bangla):")
            for gesture, word in gesture_map.items():
                translated = translation_for(word, caption_language) or roman_bengali_for(word)
                print(f"  {gesture:<16} {word:<20} {translated}")

        elif mode == 2:
            print("\nMode 2 - ISL Numbers (0-9):")
            hints = {
                "0": "All fingers closed (fist)",
                "1": "Index finger up",
                "2": "Index + Middle up",
                "3": "Index + Middle + Ring up",
                "4": "Index + Middle + Ring + Pinky up",
                "5": "All fingers open (palm)",
                "6": "Thumb only up",
                "7": "Thumb + Index (L-shape)",
                "8": "Thumb + Index + Middle up",
                "9": "OK sign (thumb + index pinch)",
            }
            for digit, hint in hints.items():
                print(f"  {digit}  {BENGALI_NUMERALS[digit]}  {hint}")

        elif mode == 3:
            print("\nMode 3 - ISL Alphabets (A-Z) - rule-based detection")
            print("  Hold each hand shape steady for 0.3 seconds to recognise")

        print("\nPress 'q' quit | 'm' change mode | 'v' change voice language\n"
              + "=" * 70 + "\n")

        # Initialize MediaPipe
        holistic = mp_holistic.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Tracking state
        BUFFER_TIME = 3.0
        GESTURE_STABLE_DURATION = 0.3
        MAX_READ_FAILURES = 30

        buffer_start_time = None
        buffer_active = True
        gesture_detected = None
        gesture_stable_time = 0.0
        gesture_confidence = 0.0
        current_word = None
        current_confidence = 0.0
        head_history = deque(maxlen=10)
        buffer_remaining = BUFFER_TIME
        read_failures = 0
        last_frame_time = time.time()
        create_fitted_window(WINDOW_TITLE)
        window_fitted = False
        # The same sign has to be released before it is recognised again.
        awaiting_release = False

        while True:
            ret, frame = cap.read()
            if not ret or frame is None or not frame.size:
                read_failures += 1
                if read_failures >= MAX_READ_FAILURES:
                    print(f"[CAMERA] Lost the camera '{cam_name}' - stopping.")
                    break
                time.sleep(0.03)
                continue
            read_failures = 0

            frame = cv2.flip(frame, 1)
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image_rgb.flags.writeable = False
            results = holistic.process(image_rgb)
            image_rgb.flags.writeable = True

            frame = draw_landmarks(frame, results)

            current_time = time.time()
            # Real elapsed time, so the hold durations below are true seconds.
            dt = min(max(current_time - last_frame_time, 0.0), 0.25)
            last_frame_time = current_time

            # BUFFER LOGIC
            if buffer_active:
                if buffer_start_time is None:
                    buffer_start_time = current_time
                    print("[BUFFER] Starting 3-second buffer...")

                remaining = BUFFER_TIME - (current_time - buffer_start_time)
                if remaining > 0:
                    buffer_remaining = remaining
                else:
                    buffer_active = False
                    buffer_start_time = None
                    buffer_remaining = 0
                    print("[BUFFER] Complete! Starting gesture recognition...")

            # GESTURE RECOGNITION (only after the buffer)
            if not buffer_active:
                detected_gesture = None
                gesture_confidence = 0.0

                if mode == 1:
                    detected_gesture, gesture_confidence = detect_word_gesture(
                        results, head_history)

                elif mode == 2:
                    num_label, num_conf = detect_isl_number(results)
                    if num_label is not None:
                        detected_gesture = f"num_{num_label}"
                        gesture_confidence = num_conf
                        gesture_map[detected_gesture] = num_label

                elif mode == 3:
                    alpha_label, alpha_conf = detect_isl_alphabet(results)
                    if alpha_label is not None:
                        detected_gesture = f"alpha_{alpha_label}"
                        gesture_confidence = alpha_conf
                        gesture_map[detected_gesture] = alpha_label

                # STABILITY CHECK
                if detected_gesture and gesture_confidence > 40.0:
                    if gesture_detected == detected_gesture:
                        gesture_stable_time += dt
                        required_stability = required_hold_time(
                            detected_gesture, GESTURE_STABLE_DURATION)

                        if (gesture_stable_time >= required_stability
                                and detected_gesture in gesture_map):
                            recognized_word = gesture_map[detected_gesture]

                            if recognized_word != current_word or not awaiting_release:
                                current_word = recognized_word
                                current_confidence = min(gesture_confidence, 95.0)
                                translated = translation_for(recognized_word, caption_language)
                                shown = translated or roman_bengali_for(recognized_word) or "-"
                                print(f"[RECOGNIZED] {recognized_word}   |   {shown}"
                                      f"   (gesture: {detected_gesture})")
                                print(f"   Confidence: {gesture_confidence:.1f}% | "
                                      f"Hold: {gesture_stable_time:.2f}s")

                                if speech is not None:
                                    speech.say(recognized_word,
                                               speech_text_for(recognized_word,
                                                               speech_language))

                                # Reset buffer for the next sign
                                awaiting_release = True
                                buffer_active = True
                                buffer_start_time = current_time
                                gesture_detected = None
                                gesture_stable_time = 0.0
                                print("[BUFFER] Resetting for next gesture...")
                    else:
                        gesture_detected = detected_gesture
                        gesture_stable_time = 0.0
                else:
                    gesture_detected = None
                    gesture_stable_time = 0.0
                    awaiting_release = False

            # Draw UI
            frame = draw_prediction_info(
                frame, buffer_active, buffer_remaining if buffer_active else 0,
                current_word, current_confidence, gesture_detected,
                gesture_stable_time, gesture_confidence, mode=mode,
                language=caption_language
            )
            frame = draw_mode_banner(frame, mode)

            show_frame(WINDOW_TITLE, frame)

            key = cv2.waitKey(1) & 0xFF

            if not window_fitted:
                # Windows can maximise the window when it is first shown, which
                # would push the caption below the screen edge - size it again.
                create_fitted_window(WINDOW_TITLE)
                window_fitted = True
            if key == ord('q'):
                break
            elif key == ord('v'):
                cv2.destroyWindow(WINDOW_TITLE)
                speech_language = select_speech_language_live(cap, ready)
                speech.language = speech_language
                if speech_language in ("bn", "hi"):
                    caption_language = speech_language
                print(f"\n  [VOICE] Now speaking in "
                      f"{LANGUAGE_NAMES.get(speech_language, speech_language)}\n")
                create_fitted_window(WINDOW_TITLE)
                window_fitted = False
                last_frame_time = time.time()
            elif key == ord('m'):
                cv2.destroyWindow(WINDOW_TITLE)
                mode = select_mode_live(cap)
                create_fitted_window(WINDOW_TITLE)
                window_fitted = False
                print(f"\n  [MODE] Switched to Mode {mode}: {mode_names[mode]}\n")
                # Reset recognition state
                buffer_active = True
                buffer_start_time = None
                gesture_detected = None
                gesture_stable_time = 0.0
                gesture_confidence = 0.0
                current_word = None
                current_confidence = 0.0
                head_history = deque(maxlen=10)
                last_frame_time = time.time()
                awaiting_release = False

    except KeyboardInterrupt:
        print("\n\nStopping...")
    except SystemExit:
        pass
    finally:
        if speech is not None:
            speech.shutdown()
        cap.release()
        cv2.destroyAllWindows()
        if holistic is not None:
            holistic.close()
        print("Cleaned up resources")


if __name__ == '__main__':
    main()
