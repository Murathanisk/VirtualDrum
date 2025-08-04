import cv2
import time
import math
import os
import json
from dataclasses import dataclass
from collections import deque

import pygame
import mediapipe as mp

# ========== Kullanıcı Ayarları ==========
CAM_INDEX = 0
FRAME_W, FRAME_H = 1280, 720

SOUND_DIR = os.path.join("assets", "sounds")
SOUND_PATHS = {
    "hihat": os.path.join(SOUND_DIR, "hihat.wav"),
    "snare": os.path.join(SOUND_DIR, "snare.wav"),
    "tom1":  os.path.join(SOUND_DIR, "tom1.wav"),
    "crash": os.path.join(SOUND_DIR, "crash.wav"),
}

# Vuruş parametreleri
VEL_THRESHOLD = 6.0        # aşağı yön hız eşiği (px/frame)
HIT_COOLDOWN_MS = 200      # aynı pad tekrar tetikleme bekleme (ms)
HIST_LEN = 4               # hız için kaç frame geçmişi
DRAW_DEBUG = True          # iskelet / hız bilgisi çizimi

# Baget görselleştirme
SCALE_STICK_EXTRA = 0.35   # parmak ucundan ileri ne kadar uzatalım (oran)
STICK_COLOR_BASE   = (0, 255, 0)   # bilek->parmak arası çizgi
STICK_COLOR_TIP    = (0, 200, 0)   # uzatılmış uç çizgi

# Renkler (BGR)
COLOR_HIHAT = (40, 220, 220)
COLOR_SNARE = (60, 60, 255)
COLOR_TOM1  = (60, 255, 60)
COLOR_CRASH = (0, 255, 255)
COLOR_TEXT  = (230, 230, 230)
COLOR_TIP_DOT = (0, 255, 0)
COLOR_SELECTED = (255, 255, 255)

PADS_JSON = "pads_layout.json"  # konumu kaydetmek/yüklemek için

# ========== Drum Pad Tanımı ==========
@dataclass
class DrumPad:
    name: str
    cx_pct: float   # x, 0..1
    cy_pct: float   # y, 0..1
    r_pct: float    # yarıçap (min(w,h)’e göre 0..1)
    color: tuple
    last_hit_ms: dict = None
    last_inside: dict = None

    def __post_init__(self):
        # iki el için ayrı takip
        if self.last_hit_ms is None:
            self.last_hit_ms = {"Left": 0, "Right": 0}
        if self.last_inside is None:
            self.last_inside = {"Left": False, "Right": False}

# Varsayılan yerleşim (kick yok)
DEFAULT_PADS = [
    DrumPad("hihat", 0.20, 0.35, 0.11, COLOR_HIHAT),
    DrumPad("snare", 0.50, 0.62, 0.12, COLOR_SNARE),
    DrumPad("tom1",  0.35, 0.45, 0.11, COLOR_TOM1),
    DrumPad("crash", 0.78, 0.30, 0.12, COLOR_CRASH),
]
PADS = DEFAULT_PADS.copy()


# ========== MediaPipe ==========
mp_hands  = mp.solutions.hands
mp_draw   = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

def init_audio():
    pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
    sounds = {}
    for k, p in SOUND_PATHS.items():
        try:
            sounds[k] = pygame.mixer.Sound(p)
            print(f"[OK] Ses yüklendi: {k} -> {p}")
        except Exception as e:
            print(f"[Uyarı] Ses yüklenemedi: {k} ({p}) -> {e}")
    return sounds

def play(sounds, name):
    s = sounds.get(name)
    if s:
        s.play()

def pct_to_px(pad: DrumPad, w, h):
    cx = int(pad.cx_pct * w)
    cy = int(pad.cy_pct * h)
    r  = int(pad.r_pct  * min(w, h))
    return cx, cy, r

def px_to_pct(x, y, w, h):
    return (max(0, min(1, x / max(1, w))),
            max(0, min(1, y / max(1, h))))

def point_in_circle(px, py, cx, cy, r):
    return (px - cx)**2 + (py - cy)**2 <= r**2

def draw_pads(frame, selected_idx=None):
    h, w = frame.shape[:2]
    for i, pad in enumerate(PADS):
        cx, cy, r = pct_to_px(pad, w, h)
        thickness = 3 if i == selected_idx else 2
        color = COLOR_SELECTED if i == selected_idx else pad.color
        cv2.circle(frame, (cx, cy), r, color, thickness)
        cv2.putText(frame, pad.name.upper(), (cx - r, cy - r - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)

def save_layout(path=PADS_JSON):
    data = [{"name": p.name, "cx_pct": p.cx_pct, "cy_pct": p.cy_pct, "r_pct": p.r_pct} for p in PADS]
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[OK] Pad yerleşimi kaydedildi -> {path}")

def load_layout(path=PADS_JSON):
    if not os.path.exists(path):
        return False
    try:
        with open(path, "r") as f:
            data = json.load(f)
        name_to_pad = {p.name: p for p in PADS}
        for item in data:
            p = name_to_pad.get(item["name"])
            if p:
                p.cx_pct = float(item["cx_pct"])
                p.cy_pct = float(item["cy_pct"])
                p.r_pct  = float(item["r_pct"])
        print(f"[OK] Pad yerleşimi yüklendi <- {path}")
        return True
    except Exception as e:
        print(f"[Uyarı] Yerleşim yüklenemedi: {e}")
        return False

def avg_down_velocity(hist: deque):
    # y artan yön aşağı; pozitif dy = aşağı hareket
    if len(hist) < 2:
        return 0.0
    dys = []
    for i in range(1, len(hist)):
        _, y_prev = hist[i-1]
        _, y_now  = hist[i]
        dys.append(y_now - y_prev)
    return sum(dys) / len(dys)

# ---------- Mouse Drag (sol tuş basılıyken sürükle) ----------
def make_mouse_handler(state):
    """
    state: {
      "selected_idx": None or int,
      "offset": (dx, dy),
      "w": int, "h": int
    }
    """
    def on_mouse(event, x, y, flags, param):
        sel = state.get("selected_idx", None)
        w = state.get("w", FRAME_W)
        h = state.get("h", FRAME_H)

        if event == cv2.EVENT_LBUTTONDOWN:
            # Hangi pad tıklandı?
            clicked = None
            for i, pad in enumerate(PADS):
                cx, cy, r = pct_to_px(pad, w, h)
                if point_in_circle(x, y, cx, cy, r):
                    clicked = i
                    # merkezle imleç arasındaki farkı koruyalım
                    state["offset"] = (cx - x, cy - y)
                    break
            state["selected_idx"] = clicked

        elif event == cv2.EVENT_MOUSEMOVE and sel is not None and (flags & cv2.EVENT_FLAG_LBUTTON):
            # Sürükleme: seçili pad merkezi, imleç + offset
            dx, dy = state.get("offset", (0, 0))
            new_cx = x + dx
            new_cy = y + dy
            # sınırla
            new_cx = max(0, min(w, new_cx))
            new_cy = max(0, min(h, new_cy))
            # px -> pct
            cx_pct, cy_pct = px_to_pct(new_cx, new_cy, w, h)
            PADS[sel].cx_pct = cx_pct
            PADS[sel].cy_pct = cy_pct

        elif event == cv2.EVENT_LBUTTONUP:
            state["selected_idx"] = None
            state["offset"] = (0, 0)

    return on_mouse

def main():
    global DRAW_DEBUG

    # Ses
    sounds = init_audio()

    # Varsayılan pad dizilimini yükle (varsa)
    for i, pad in enumerate(DEFAULT_PADS):
        if i < len(DEFAULT_PADS):
            # derin kopya yerine değerleri tek tek ata
            PADS[i].name   = pad.name
            PADS[i].cx_pct = pad.cx_pct
            PADS[i].cy_pct = pad.cy_pct
            PADS[i].r_pct  = pad.r_pct
            PADS[i].color  = pad.color
            PADS[i].last_hit_ms = {"Left": 0, "Right": 0}
            PADS[i].last_inside = {"Left": False, "Right": False}

    load_layout(PADS_JSON)  # kayıt varsa uygula

    # Kamera
    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    if not cap.isOpened():
        print("Kamera açılamadı.")
        return

    # İki el için ayrı hız geçmişi
    stick_hist_L = deque(maxlen=HIST_LEN)
    stick_hist_R = deque(maxlen=HIST_LEN)

    # Mouse sürükleme durumu
    win_name = "Virtual Drum (Drag pads: LMB | s: save | r: reset | d: debug | q: quit)"
    state = {"selected_idx": None, "offset": (0, 0), "w": FRAME_W, "h": FRAME_H}
    cv2.namedWindow(win_name)
    cv2.setMouseCallback(win_name, make_mouse_handler(state))

    with mp_hands.Hands(
        model_complexity=1,
        max_num_hands=2,               # İKİ EL
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    ) as hands:

        print("Baslatildi. q: cikis, d: debug, s: kaydet, r: reset")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            state["w"], state["h"] = w, h  # mouse handler için anlık boyut

            # Overlay: pad'ler
            draw_pads(frame, selected_idx=state["selected_idx"])

            # El algılama
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            if result.multi_hand_landmarks and result.multi_handedness:
                for idx, (hand, handness) in enumerate(zip(result.multi_hand_landmarks, result.multi_handedness)):

                    handed_label = handness.classification[0].label  # "Left" | "Right"

                    if DRAW_DEBUG:
                        mp_draw.draw_landmarks(
                            frame, hand, mp_hands.HAND_CONNECTIONS,
                            mp_styles.get_default_hand_landmarks_style(),
                            mp_styles.get_default_hand_connections_style()
                        )

                    # Bilek (0), işaret parmağı ucu (8)
                    wrist_lm = hand.landmark[0]
                    tip_lm   = hand.landmark[8]
                    wx, wy = int(wrist_lm.x * w), int(wrist_lm.y * h)
                    px, py = int(tip_lm.x   * w), int(tip_lm.y   * h)

                    # Baget çizimi
                    cv2.line(frame, (wx, wy), (px, py), STICK_COLOR_BASE, 3)

                    dx, dy = (px - wx), (py - wy)
                    length = math.hypot(dx, dy) + 1e-6
                    ux, uy = dx / length, dy / length
                    ext_len = int(length * SCALE_STICK_EXTRA)
                    ex, ey = int(px + ux * ext_len), int(py + uy * ext_len)

                    cv2.line(frame, (px, py), (ex, ey), STICK_COLOR_TIP, 6)
                    cv2.circle(frame, (ex, ey), 6, STICK_COLOR_TIP, -1)

                    if DRAW_DEBUG:
                        cv2.circle(frame, (px, py), 5, COLOR_TIP_DOT, -1)

                    # Hız: el bazlı
                    if handed_label == "Left":
                        stick_hist_L.append((ex, ey))
                        vel_down = avg_down_velocity(stick_hist_L)
                    else:
                        stick_hist_R.append((ex, ey))
                        vel_down = avg_down_velocity(stick_hist_R)

                    if DRAW_DEBUG:
                        cv2.putText(frame, f"{handed_label} v: {vel_down:.2f}",
                                    (10, 30 + 30 * idx),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 220, 50), 2, cv2.LINE_AA)

                    # Vuruş: baget ucu pad'e GİRERKEN + aşağı hız + cooldown
                    now_ms = int(time.time() * 1000)
                    for pad in PADS:
                        cx, cy, r = pct_to_px(pad, w, h)
                        inside_now = point_in_circle(ex, ey, cx, cy, r)

                        entry = (inside_now and not pad.last_inside[handed_label])
                        enough_time = now_ms - pad.last_hit_ms[handed_label] >= HIT_COOLDOWN_MS

                        if entry and vel_down >= VEL_THRESHOLD and enough_time:
                            play(sounds, pad.name)
                            pad.last_hit_ms[handed_label] = now_ms
                            # kısa flash
                            cv2.circle(frame, (cx, cy), r, pad.color, -1)
                            cv2.putText(frame, f"{handed_label} HIT: {pad.name.upper()}",
                                        (10, 90 + 30 * idx),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

                        pad.last_inside[handed_label] = inside_now
            else:
                stick_hist_L.clear()
                stick_hist_R.clear()
                for pad in PADS:
                    pad.last_inside["Left"] = False
                    pad.last_inside["Right"] = False

            # UI
            cv2.putText(frame, "Drag pads: LMB | s: save | r: reset | d: debug | q: quit",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 230, 255), 2, cv2.LINE_AA)

            cv2.imshow(win_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('d'):
                DRAW_DEBUG = not DRAW_DEBUG
            elif key == ord('s'):
                save_layout(PADS_JSON)
            elif key == ord('r'):
                # Varsayılana dön
                for i, pad in enumerate(DEFAULT_PADS):
                    PADS[i].cx_pct = pad.cx_pct
                    PADS[i].cy_pct = pad.cy_pct
                    PADS[i].r_pct  = pad.r_pct
                print("[OK] Varsayilan pad yerlesimi geri yuklendi.")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
