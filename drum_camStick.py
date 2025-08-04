# === Virtual Drum Game v3.0 ===
"""
Özellikler
==========
1. Ana menü (oyuna başla, şarkı seç, çıkış)
2. Şarkı seçme ekranı – assets/songs klasöründeki .mp3/.wav/.ogg dosyalarını listeler
3. Oyun ekranı
   • Sağ‑alt köşede ▶ PLAY / ■ STOP butonları (mouse ile tıklanabilir)
   • Müzik çalarken pad’lerle bateri çalabilme
   • Kısayollar: M menü | S kaydet | R reset | P play/pause | Q çıkış
4. Eski pad algısı, HSV ayarı, düzen kaydetme bozulmadan durur
"""

import cv2
import numpy as np
import time
import os
import json
from dataclasses import dataclass
from collections import deque
import pygame
from typing import List, Optional

# ========= Kullanıcı Ayarları =========
CAM_INDEX = 0
FRAME_W, FRAME_H = 1280, 720

SOUND_DIR = os.path.join("assets", "sounds")
SONG_DIR  = os.path.join("assets", "songs")

SOUND_PATHS = {
    "hihat": os.path.join(SOUND_DIR, "hihat.wav"),
    "snare": os.path.join(SOUND_DIR, "snare.wav"),
    "tom1":  os.path.join(SOUND_DIR, "tom1.wav"),
    "crash": os.path.join(SOUND_DIR, "crash.wav"),
}

# Vuruş algısı
VEL_THRESHOLD = 6.0         # aşağı yön ortalama hız (px/frame)
HIT_COOLDOWN_MS = 5       # aynı pad'i tekrar tetiklemeden önce bekleme (ms)
HIST_LEN = 4                # hız için geçmiş frame sayısı
MIN_AREA = 120              # kontur min. alan (gürültüyü elemek için)

# Renkler
COLOR_HIHAT = (40, 220, 220)
COLOR_SNARE = (60, 60, 255)
COLOR_TOM1  = (60, 60, 255)
COLOR_CRASH = (0, 255, 255)
COLOR_TEXT  = (230, 230, 230)
COLOR_SELECTED = (255, 255, 255)
COLOR_BTN_BG = (60, 60, 60)
COLOR_BTN_BORDER = (200, 200, 200)
COLOR_BTN_TEXT = (255, 255, 255)

TIP_COLOR = (0, 200, 0)

# Ses eşleme
VEL_MIN = 6.0
VEL_MAX = 22.0
VEL_GAMMA = 0.8

def vel_to_vol(v: float) -> float:
    x = (v - VEL_MIN) / (VEL_MAX - VEL_MIN)
    x = min(1.0, max(0.0, x))
    return x ** VEL_GAMMA

# Yerleşim dosyası
PADS_JSON = "pads_layout.json"

# ========= Drum Pad =========
@dataclass
class DrumPad:
    name: str
    cx_pct: float
    cy_pct: float
    r_pct: float
    color: tuple
    last_hit_ms: int = 0
    last_inside: bool = False

DEFAULT_PADS = [
    DrumPad("hihat", 0.20, 0.35, 0.11, COLOR_HIHAT),
    DrumPad("snare", 0.50, 0.62, 0.12, COLOR_SNARE),
    DrumPad("tom1",  0.35, 0.45, 0.11, COLOR_TOM1),
    DrumPad("crash", 0.78, 0.30, 0.12, COLOR_CRASH),
]
PADS: List[DrumPad] = [DrumPad(**vars(p)) for p in DEFAULT_PADS]

# ========= Ses =========

def init_audio():
    pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
    pygame.mixer.set_num_channels(32)
    sounds = {}
    for k, p in SOUND_PATHS.items():
        try:
            sounds[k] = pygame.mixer.Sound(p)
            print(f"[OK] Ses yüklendi: {k}")
        except Exception as e:
            print(f"[Uyarı] Ses yüklenemedi: {k} -> {e}")
    return sounds


def play_hit(sounds, name: str, volume: float):
    s = sounds.get(name)
    if s:
        ch = s.play()
        if ch:
            ch.set_volume(volume)

# ========= Yardımcı Fonksiyonlar =========

def pct_to_px(pad: DrumPad, w: int, h: int):
    return int(pad.cx_pct * w), int(pad.cy_pct * h), int(pad.r_pct * min(w, h))


def px_to_pct(x: int, y: int, w: int, h: int):
    return (max(0, min(1, x / max(1, w))), max(0, min(1, y / max(1, h))))


def point_in_circle(px: int, py: int, cx: int, cy: int, r: int) -> bool:
    return (px - cx) ** 2 + (py - cy) ** 2 <= r ** 2


def point_in_rect(px: int, py: int, rect):
    if rect is None:
        return False
    x, y, w, h = rect
    return x <= px <= x + w and y <= py <= y + h


def draw_pads(frame, selected_idx: Optional[int] = None):
    h, w = frame.shape[:2]
    for i, pad in enumerate(PADS):
        cx, cy, r = pct_to_px(pad, w, h)
        color = COLOR_SELECTED if i == selected_idx else pad.color
        cv2.circle(frame, (cx, cy), r, color, 3 if i == selected_idx else 2)
        cv2.putText(frame, pad.name.upper(), (cx - r, cy - r - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)


# ========= Pad Yerleşimi =========

def save_layout(path=PADS_JSON):
    data = [vars(pad) for pad in PADS]
    for d in data:
        d.pop('last_hit_ms', None)
        d.pop('last_inside', None)
        d.pop('color', None)  # color zaten sabit
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"[OK] Yerleşim kaydedildi → {path}")


def load_layout(path=PADS_JSON):
    if not os.path.exists(path):
        return False
    try:
        with open(path) as f:
            loaded = json.load(f)
        name_to_pad = {p.name: p for p in PADS}
        for item in loaded:
            pad = name_to_pad.get(item['name'])
            if pad:
                pad.cx_pct = item['cx_pct']
                pad.cy_pct = item['cy_pct']
                pad.r_pct  = item['r_pct']
        print(f"[OK] Yerleşim yüklendi ← {path}")
        return True
    except Exception as e:
        print(f"[Uyarı] Yerleşim okunamadı: {e}")
        return False

# ========= HSV =========

def create_hsv_trackbar(win="HSV Tuning"):
    cv2.namedWindow(win)
    vals = [("H_low", 35), ("H_high", 85), ("S_low", 60), ("S_high", 255), ("V_low", 60), ("V_high", 255)]
    for name, init in vals:
        high = 179 if 'H' in name else 255
        cv2.createTrackbar(name, win, init, high, lambda x: None)


def get_hsv_range(win="HSV Tuning"):
    h_low  = cv2.getTrackbarPos("H_low", win)
    h_high = cv2.getTrackbarPos("H_high", win)
    s_low  = cv2.getTrackbarPos("S_low", win)
    s_high = cv2.getTrackbarPos("S_high", win)
    v_low  = cv2.getTrackbarPos("V_low", win)
    v_high = cv2.getTrackbarPos("V_high", win)
    lower = np.array([min(h_low, h_high), min(s_low, s_high), min(v_low, v_high)])
    upper = np.array([max(h_low, h_high), max(s_low, s_high), max(v_low, v_high)])
    return lower, upper


def find_tip(frame_bgr, lower, upper):
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower, upper)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    tip = None
    if cnts:
        for c in sorted(cnts, key=cv2.contourArea, reverse=True):
            if cv2.contourArea(c) < MIN_AREA:
                continue
            M = cv2.moments(c)
            if M['m00'] == 0:
                continue
            tip = (int(M['m10'] / M['m00']), int(M['m01'] / M['m00']))
            break
    return tip, mask


def avg_down_velocity(hist: deque):
    if len(hist) < 2:
        return 0.0
    return sum(hist[i][1] - hist[i-1][1] for i in range(1, len(hist))) / (len(hist) - 1)

# ========= Şarkılar =========

def list_songs() -> List[str]:
    if not os.path.isdir(SONG_DIR):
        return []
    files = [f for f in os.listdir(SONG_DIR) if f.lower().endswith((".mp3", ".wav", ".ogg"))]
    return sorted(files)


def show_song_selection(current: Optional[str]):
    songs = list_songs()
    if not songs:
        print("[Uyarı] Şarkı bulunamadı – assets/songs klasörüne dosya ekleyin.")
        return None
    idx = 0 if current not in songs else songs.index(current)
    win = "Şarkı Seç"
    cv2.namedWindow(win, cv2.WINDOW_GUI_NORMAL)
    font = cv2.FONT_HERSHEY_SIMPLEX
    while True:
        frame = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
        y0 = 180
        for i, song in enumerate(songs):
            y = y0 + i * 40
            color = (0, 255, 255) if i == idx else COLOR_BTN_TEXT
            cv2.putText(frame, ("→ " if i == idx else "   ") + song, (320, y), font, 1.1, color, 2)
        cv2.putText(frame, "ENTER: Seç | ESC: İptal", (320, y0 - 60), font, 0.9, COLOR_BTN_TEXT, 2)
        cv2.imshow(win, frame)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord('q'), 27):  # esc/q
            cv2.destroyWindow(win)
            return current
        elif key in (13, 10):  # enter
            cv2.destroyWindow(win)
            return songs[idx]
        elif key in (ord('w'), 2490368):  # up
            idx = (idx - 1) % len(songs)
        elif key in (ord('s'), 2621440):  # down
            idx = (idx + 1) % len(songs)

# ========= Mouse Handler =========

def make_mouse_handler(state):
    def cb(event, x, y, flags, param):
        sel = state.get('sel')
        w, h = state['w'], state['h']
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked_pad = None
            for i, pad in enumerate(PADS):
                cx, cy, r = pct_to_px(pad, w, h)
                if point_in_circle(x, y, cx, cy, r):
                    clicked_pad = i
                    state['offset'] = (cx - x, cy - y)
                    break
            state['sel'] = clicked_pad
            if clicked_pad is None:  # buttonlar
                if point_in_rect(x, y, state.get('play_rect')):
                    state['play_clicked'] = True
                elif point_in_rect(x, y, state.get('stop_rect')):
                    state['stop_clicked'] = True
        elif event == cv2.EVENT_MOUSEMOVE and sel is not None and (flags & cv2.EVENT_FLAG_LBUTTON):
            dx, dy = state['offset']
            new_cx = max(0, min(w, x + dx))
            new_cy = max(0, min(h, y + dy))
            PADS[sel].cx_pct, PADS[sel].cy_pct = px_to_pct(new_cx, new_cy, w, h)
        elif event == cv2.EVENT_LBUTTONUP:
            state['sel'] = None
    return cb

# ========= Ana Menü =========

def show_main_menu(selected_song: Optional[str]):
    win = "Virtual Drum | Menü"
    cv2.namedWindow(win, cv2.WINDOW_GUI_NORMAL)
    big, small = cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_SIMPLEX
    while True:
        frame = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
        cv2.putText(frame, "VIRTUAL DRUM", (180, 200), big, 2.2, (0, 255, 255), 4)
        cv2.putText(frame, "SPACE : Oyuna Başla", (360, 340), small, 1.3, COLOR_BTN_TEXT, 2)
        cv2.putText(frame, "S     : Şarkı Seç",  (360, 390), small, 1.3, COLOR_BTN_TEXT, 2)
        cv2.putText(frame, "Q     : Çıkış",      (360, 440), small, 1.3, COLOR_BTN_TEXT, 2)
        if selected_song:
            cv2.putText(frame, f"Seçili: {os.path.basename(selected_song)}", (360, 500), small, 1.1, (0, 220, 220), 2)
        cv2.imshow(win, frame)
        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            cv2.destroyWindow(win)
            return 'quit', selected_song
        elif key == ord('s'):
            selected_song = show_song_selection(os.path.basename(selected_song) if selected_song else None)
        elif key == ord(' '):
            cv2.destroyWindow(win)
            return 'start', selected_song

# ========= Oyun =========

def draw_button(frame, text, pos, size):
    x, y = pos
    w, h = size
    cv2.rectangle(frame, (x, y), (x + w, y + h), COLOR_BTN_BORDER, 2)
    cv2.rectangle(frame, (x, y), (x + w, y + h), COLOR_BTN_BG, -1)
    txt_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    tx = x + (w - txt_size[0]) // 2
    ty = y + (h + txt_size[1]) // 2
    cv2.putText(frame, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOR_BTN_TEXT, 2)


def run_game(sounds, song_path: Optional[str]):
    load_layout(PADS_JSON)

    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    if not cap.isOpened():
        print("Kamera açılamadı.")
        return 'quit'

    create_hsv_trackbar()
    win = "Virtual Drum | Oyun"
    cv2.namedWindow(win)

    state = {'sel': None, 'offset': (0, 0), 'w': FRAME_W, 'h': FRAME_H,
             'play_rect': None, 'stop_rect': None,
             'play_clicked': False, 'stop_clicked': False}
    cv2.setMouseCallback(win, make_mouse_handler(state))

    tip_hist = deque(maxlen=HIST_LEN)
    hits = 0
    music_playing = False

    if song_path and os.path.isfile(song_path):
        try:
            pygame.mixer.music.load(song_path)
            pygame.mixer.music.set_volume(0.75)
        except Exception as e:
            print(f"[Uyarı] Şarkı yüklenemedi: {e}")
            song_path = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        state['w'], state['h'] = w, h

        draw_pads(frame, state['sel'])

        lower, upper = get_hsv_range()
        tip, mask = find_tip(frame, lower, upper)

        # mask önizlemesi
        msmall = cv2.resize(mask, (200, 112))
        frame[10:122, w - 210:w - 10] = cv2.cvtColor(msmall, cv2.COLOR_GRAY2BGR)

        if tip:
            tx, ty = tip
            cv2.circle(frame, (tx, ty), 8, TIP_COLOR, -1)
            tip_hist.append(tip)
            vel_down = avg_down_velocity(tip_hist)
            now_ms = int(time.time() * 1000)
            for pad in PADS:
                cx, cy, r = pct_to_px(pad, w, h)
                inside = point_in_circle(tx, ty, cx, cy, r)
                entry = inside and not pad.last_inside
                cooldown_ok = now_ms - pad.last_hit_ms >= HIT_COOLDOWN_MS
                if entry and vel_down >= VEL_THRESHOLD and cooldown_ok:
                    vol = vel_to_vol(vel_down)
                    play_hit(sounds, pad.name, vol)
                    pad.last_hit_ms = now_ms
                    hits += 1
                pad.last_inside = inside
        else:
            tip_hist.clear()
            for pad in PADS:
                pad.last_inside = False

        # --- HUD ---
        cv2.putText(frame, f"HITS: {hits}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 230, 255), 2)
        cv2.putText(frame, "m: menu | s: save | r: reset | p: play/pause | q: quit", (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_TEXT, 2)
        if song_path:
            cv2.putText(frame, os.path.basename(song_path), (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)

        # --- Butonlar ---
        btn_size = (80, 50)
        play_pos = (w - 190, h - 70)
        stop_pos = (w - 100, h - 70)
        draw_button(frame, "▶", play_pos, btn_size)
        draw_button(frame, "■", stop_pos, btn_size)
        state['play_rect'] = (*play_pos, *btn_size)
        state['stop_rect'] = (*stop_pos, *btn_size)

        cv2.imshow(win, frame)

        # --- Mouse buton tıklama ---
        if state.pop('play_clicked', False):
            if song_path:
                pygame.mixer.music.play(-1)
                music_playing = True
        if state.pop('stop_clicked', False):
            pygame.mixer.music.stop()
            music_playing = False

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('m'):
            break  # menüye dön
        elif key == ord('s'):
            save_layout()
        elif key == ord('r'):
            for i, d in enumerate(DEFAULT_PADS):
                PADS[i].cx_pct, PADS[i].cy_pct, PADS[i].r_pct = d.cx_pct, d.cy_pct, d.r_pct
        elif key == ord('p'):
            if song_path:
                if music_playing:
                    pygame.mixer.music.pause()
                    music_playing = False
                else:
                    pygame.mixer.music.unpause() if pygame.mixer.music.get_pos() != -1 else pygame.mixer.music.play(-1)
                    music_playing = True

    pygame.mixer.music.stop()
    cap.release()
    cv2.destroyWindow(win)
    return 'menu' if key == ord('m') else 'quit'

# ========= Ana Akış =========

def main():
    sounds = init_audio()
    selected_song = None
    while True:
        action, selected_song = show_main_menu(selected_song)
        if action == 'quit':
            break
        elif action == 'start':
            outcome = run_game(sounds, os.path.join(SONG_DIR, selected_song) if selected_song else None)
            if outcome == 'quit':
                break
    cv2.destroyAllWindows()
    print("Güle güle!")


if __name__ == '__main__':
    main()
