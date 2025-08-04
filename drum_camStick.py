# === Virtual Drum Game v3.1 ===
"""
Özellikler
==========
1. Ana menü (oyuna başla, şarkı seç, çıkış)
2. Şarkı seçme ekranı – assets/songs klasöründeki .mp3/.wav/.ogg dosyalarını listeler
3. Oyun ekranı
   • Sağ-alt köşede ▶ PLAY / ■ STOP butonları (mouse ile tıklanabilir)
   • Müzik çalarken pad’lerle bateri çalabilme
   • Kısayollar:
       M menü   | S kaydet | R reset | P play/pause | Q çıkış
       K metronom on/off    | [ BPM-5 | ] BPM+5
4. Metronom: ayarlanabilir BPM (20-300) – HUD’da BPM: 120 (ON/OFF)
5. Eski pad algısı, HSV ayarı, düzen kaydetme bozulmadan durur
"""

import cv2, numpy as np, time, os, json, pygame
from dataclasses import dataclass
from collections import deque
from typing import List, Optional

# ========= Kullanıcı Ayarları =========
CAM_INDEX = 0
FRAME_W, FRAME_H = 1280, 720
DEFAULT_BPM = 120
BPM_STEP    = 5

SOUND_DIR = os.path.join("assets", "sounds")
SONG_DIR  = os.path.join("assets", "songs")

SOUND_PATHS = {
    "hihat": os.path.join(SOUND_DIR, "hihat.wav"),
    "snare": os.path.join(SOUND_DIR, "snare.wav"),
    "tom1":  os.path.join(SOUND_DIR, "tom1.wav"),
    "crash": os.path.join(SOUND_DIR, "crash.wav"),
    "metro": os.path.join(SOUND_DIR, "hihat.wav"),   # metronom “tik”
}

# Vuruş algısı
VEL_THRESHOLD   = 6.0   # aşağı yön ort. hız (px/frame)
HIT_COOLDOWN_MS = 5
HIST_LEN        = 4
MIN_AREA        = 120

# Renkler
COLOR_HIHAT = (40, 220, 220)
COLOR_SNARE = (60, 60, 255)
COLOR_TOM1  = (60, 60, 255)
COLOR_CRASH = (0, 255, 255)
COLOR_TEXT  = (230, 230, 230)
COLOR_SELECTED = (255, 255, 255)
COLOR_BTN_BG   = (60, 60, 60)
COLOR_BTN_BORDER = (200, 200, 200)
COLOR_BTN_TEXT   = (255, 255, 255)
TIP_COLOR   = (0, 200, 0)

# Ses eşleme
VEL_MIN, VEL_MAX, VEL_GAMMA = 6.0, 22.0, 0.8
def vel_to_vol(v: float) -> float:
    x = (v - VEL_MIN) / (VEL_MAX - VEL_MIN)
    x = min(1.0, max(0.0, x))
    return x ** VEL_GAMMA

PADS_JSON = "pads_layout.json"

# ========= Drum Pad =========
@dataclass
class DrumPad:
    name: str; cx_pct: float; cy_pct: float; r_pct: float; color: tuple
    last_hit_ms: int = 0; last_inside: bool = False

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
    pygame.mixer.set_num_channels(33)    # normal 0-31, metronom 32
    metro_channel = pygame.mixer.Channel(32)
    metro_channel.set_volume(0.6)
    sounds = {}
    for k, p in SOUND_PATHS.items():
        try:
            sounds[k] = pygame.mixer.Sound(p)
            print(f"[OK] Ses yüklendi: {k}")
        except Exception as e:
            print(f"[Uyarı] Ses yüklenemedi: {k} -> {e}")
    return sounds, metro_channel

def play_hit(sounds, name: str, volume: float):
    s = sounds.get(name)
    if s:
        ch = s.play()
        if ch: ch.set_volume(volume)

# ========= Yardımcı Fonksiyonlar =========
def pct_to_px(pad: DrumPad, w: int, h: int): return int(pad.cx_pct*w), int(pad.cy_pct*h), int(pad.r_pct*min(w,h))
def px_to_pct(x,y,w,h): return (max(0,min(1,x/max(1,w))), max(0,min(1,y/max(1,h))))
def point_in_circle(px,py,cx,cy,r): return (px-cx)**2+(py-cy)**2<=r**2
def point_in_rect(px,py,rect): 
    if rect is None: return False
    x,y,w,h=rect; return x<=px<=x+w and y<=py<=y+h

def draw_pads(frame, sel: Optional[int]):
    h,w=frame.shape[:2]
    for i,pad in enumerate(PADS):
        cx,cy,r = pct_to_px(pad,w,h)
        color = COLOR_SELECTED if i==sel else pad.color
        cv2.circle(frame,(cx,cy),r,color,3 if i==sel else 2)
        cv2.putText(frame,pad.name.upper(),(cx-r,cy-r-6),cv2.FONT_HERSHEY_SIMPLEX,0.8,color,2)

# ========= Pad Yerleşimi =========
def save_layout(path=PADS_JSON):
    data=[{k:v for k,v in vars(p).items() if k in ("name","cx_pct","cy_pct","r_pct")} for p in PADS]
    with open(path,"w") as f: json.dump(data,f,indent=2)
    print(f"[OK] Yerleşim kaydedildi → {path}")

def load_layout(path=PADS_JSON):
    if not os.path.exists(path): return False
    try:
        with open(path) as f: loaded=json.load(f)
        mp={p.name:p for p in PADS}
        for d in loaded:
            if d["name"] in mp:
                mp[d["name"]].cx_pct=d["cx_pct"]; mp[d["name"]].cy_pct=d["cy_pct"]; mp[d["name"]].r_pct=d["r_pct"]
        print(f"[OK] Yerleşim yüklendi ← {path}"); return True
    except Exception as e:
        print(f"[Uyarı] Yerleşim okunamadı: {e}"); return False

# ========= HSV =========
def create_hsv_trackbar(win="HSV Tuning"):
    cv2.namedWindow(win)
    for name,init in [("H_low",35),("H_high",85),("S_low",60),("S_high",255),("V_low",60),("V_high",255)]:
        cv2.createTrackbar(name,win,init,179 if 'H' in name else 255,lambda x:None)
def get_hsv_range(win="HSV Tuning"):
    vals=[cv2.getTrackbarPos(n,win) for n in ("H_low","H_high","S_low","S_high","V_low","V_high")]
    l=np.array([min(vals[0],vals[1]),min(vals[2],vals[3]),min(vals[4],vals[5])])
    u=np.array([max(vals[0],vals[1]),max(vals[2],vals[3]),max(vals[4],vals[5])]); return l,u
def find_tip(frame_bgr,lower,upper):
    hsv=cv2.cvtColor(frame_bgr,cv2.COLOR_BGR2HSV); mask=cv2.inRange(hsv,lower,upper)
    k=np.ones((5,5),np.uint8); mask=cv2.morphologyEx(cv2.morphologyEx(mask,cv2.MORPH_OPEN,k),cv2.MORPH_CLOSE,k)
    cnts,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); tip=None
    for c in sorted(cnts,key=cv2.contourArea,reverse=True):
        if cv2.contourArea(c)<MIN_AREA: continue
        M=cv2.moments(c); 
        if M['m00']==0: continue
        tip=(int(M['m10']/M['m00']),int(M['m01']/M['m00'])); break
    return tip,mask
def avg_down_velocity(hist: deque):
    if len(hist)<2: return 0.0
    return sum(hist[i][1]-hist[i-1][1] for i in range(1,len(hist)))/(len(hist)-1)

# ========= Şarkılar =========
def list_songs():
    return sorted(f for f in os.listdir(SONG_DIR) if f.lower().endswith((".mp3",".wav",".ogg"))) if os.path.isdir(SONG_DIR) else []
def show_song_selection(current: Optional[str]):
    songs=list_songs()
    if not songs: print("[Uyarı] Şarkı bulunamadı – assets/songs klasörüne dosya ekleyin."); return None
    idx = songs.index(current) if current in songs else 0
    win="Şarkı Seç"; cv2.namedWindow(win,cv2.WINDOW_GUI_NORMAL); font=cv2.FONT_HERSHEY_SIMPLEX
    while True:
        frame=np.zeros((FRAME_H,FRAME_W,3),np.uint8)
        for i,s in enumerate(songs):
            y=180+i*40; col=(0,255,255) if i==idx else COLOR_BTN_TEXT
            cv2.putText(frame,("→ " if i==idx else "   ")+s,(320,y),font,1.1,col,2)
        cv2.putText(frame,"ENTER: Seç | ESC: İptal",(320,120),font,0.9,COLOR_BTN_TEXT,2)
        cv2.imshow(win,frame)
        key=cv2.waitKey(30)&0xFF
        if key in (27,ord('q')): cv2.destroyWindow(win); return current
        elif key in (13,10): cv2.destroyWindow(win); return songs[idx]
        elif key in (2490368,ord('w')): idx=(idx-1)%len(songs)
        elif key in (2621440,ord('s')): idx=(idx+1)%len(songs)

# ========= Mouse Handler =========
def make_mouse_handler(state):
    def cb(event,x,y,flags,param):
        sel=state.get('sel'); w,h=state['w'],state['h']
        if event==cv2.EVENT_LBUTTONDOWN:
            clicked=None
            for i,p in enumerate(PADS):
                if point_in_circle(x,y,*pct_to_px(p,w,h)): clicked=i; state['offset']=(pct_to_px(p,w,h)[0]-x,pct_to_px(p,w,h)[1]-y); break
            state['sel']=clicked
            if clicked is None:
                if point_in_rect(x,y,state.get('play_rect')): state['play_clicked']=True
                elif point_in_rect(x,y,state.get('stop_rect')): state['stop_clicked']=True
        elif event==cv2.EVENT_MOUSEMOVE and sel is not None and (flags&cv2.EVENT_FLAG_LBUTTON):
            dx,dy=state['offset']; PADS[sel].cx_pct,PADS[sel].cy_pct = px_to_pct(max(0,min(w,x+dx)),max(0,min(h,y+dy)),w,h)
        elif event==cv2.EVENT_LBUTTONUP: state['sel']=None
    return cb

# ========= Ana Menü =========
def show_main_menu(selected_song):
    win="Virtual Drum | Menü"; cv2.namedWindow(win,cv2.WINDOW_GUI_NORMAL)
    big,small=cv2.FONT_HERSHEY_DUPLEX,cv2.FONT_HERSHEY_SIMPLEX
    while True:
        frame=np.zeros((FRAME_H,FRAME_W,3),np.uint8)
        cv2.putText(frame,"VIRTUAL DRUM",(180,200),big,2.2,(0,255,255),4)
        cv2.putText(frame,"SPACE : Oyuna Başla",(360,340),small,1.3,COLOR_BTN_TEXT,2)
        cv2.putText(frame,"S     : Şarkı Seç",(360,390),small,1.3,COLOR_BTN_TEXT,2)
        cv2.putText(frame,"Q     : Çıkış",(360,440),small,1.3,COLOR_BTN_TEXT,2)
        if selected_song:
            cv2.putText(frame,f"Seçili: {os.path.basename(selected_song)}",(360,500),small,1.1,(0,220,220),2)
        cv2.imshow(win,frame)
        k=cv2.waitKey(30)&0xFF
        if k==ord('q'): cv2.destroyWindow(win); return 'quit',selected_song
        elif k==ord('s'): selected_song=show_song_selection(os.path.basename(selected_song) if selected_song else None)
        elif k==ord(' '): cv2.destroyWindow(win); return 'start',selected_song

# ========= Oyun =========
def draw_button(frame,text,pos,size):
    x,y=pos; w,h=size
    cv2.rectangle(frame,(x,y),(x+w,y+h),COLOR_BTN_BORDER,2)
    cv2.rectangle(frame,(x,y),(x+w,y+h),COLOR_BTN_BG,-1)
    ts,_=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,0.9,2)
    cv2.putText(frame,text,(x+(w-ts[0])//2,y+(h+ts[1])//2),cv2.FONT_HERSHEY_SIMPLEX,0.9,COLOR_BTN_TEXT,2)

def run_game(sounds,metro_ch,song_path):
    load_layout(PADS_JSON)

    cap=cv2.VideoCapture(CAM_INDEX); cap.set(cv2.CAP_PROP_FRAME_WIDTH,FRAME_W); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,FRAME_H)
    if not cap.isOpened(): print("Kamera açılamadı."); return 'quit'

    create_hsv_trackbar(); win="Virtual Drum | Oyun"; cv2.namedWindow(win)
    state={'sel':None,'offset':(0,0),'w':FRAME_W,'h':FRAME_H,'play_rect':None,'stop_rect':None,'play_clicked':False,'stop_clicked':False}
    cv2.setMouseCallback(win,make_mouse_handler(state))

    tip_hist=deque(maxlen=HIST_LEN); hits=0; music_playing=False
    bpm=DEFAULT_BPM; metro_on=False; interval_ms=60000//bpm; next_tick=pygame.time.get_ticks()

    if song_path and os.path.isfile(song_path):
        try: pygame.mixer.music.load(song_path); pygame.mixer.music.set_volume(0.75)
        except Exception as e: print(f"[Uyarı] Şarkı yüklenemedi: {e}"); song_path=None

    while True:
        ok,frame=cap.read(); now_ms=pygame.time.get_ticks()
        # --- Metronom -------------------------------------------------------
        while metro_on and now_ms >= next_tick:
            metro_ch.play(sounds["metro"])      # ← metro_channel’ı kullanıyoruz
            next_tick += interval_ms    
        # -------------------------------------------------------------------
        if not ok: break
        frame=cv2.flip(frame,1); h,w=frame.shape[:2]; state['w'],state['h']=w,h

        draw_pads(frame,state['sel'])
        lower,upper=get_hsv_range(); tip,mask=find_tip(frame,lower,upper)

        # mask önizlemesi
        frame[10:122,w-210:w-10]=cv2.cvtColor(cv2.resize(mask,(200,112)),cv2.COLOR_GRAY2BGR)

        if tip:
            tx,ty=tip; cv2.circle(frame,(tx,ty),8,TIP_COLOR,-1); tip_hist.append(tip)
            vel_down=avg_down_velocity(tip_hist)
            t_ms=int(time.time()*1000)
            for p in PADS:
                cx,cy,r=pct_to_px(p,w,h); inside=point_in_circle(tx,ty,cx,cy,r)
                entry=inside and not p.last_inside
                if entry and vel_down>=VEL_THRESHOLD and t_ms-p.last_hit_ms>=HIT_COOLDOWN_MS:
                    play_hit(sounds,p.name,vel_to_vol(vel_down)); p.last_hit_ms=t_ms; hits+=1
                p.last_inside=inside
        else:
            tip_hist.clear(); [setattr(p,'last_inside',False) for p in PADS]

        # --- HUD ------------------------------------------------------------
        cv2.putText(frame,f"HITS: {hits}",(20,40),cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,230,255),2)
        cv2.putText(frame,f"BPM: {bpm} ({'ON' if metro_on else 'OFF'})",(w-260,40),cv2.FONT_HERSHEY_SIMPLEX,0.8,
                    (180,255,180) if metro_on else (160,160,160),2)
        cv2.putText(frame,"m: menu | s: save | r: reset | p: play/pause | q: quit",(20,h-20),
                    cv2.FONT_HERSHEY_SIMPLEX,0.65,COLOR_TEXT,2)
        if song_path: cv2.putText(frame,os.path.basename(song_path),(20,80),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,200,0),2)

        # --- Butonlar -------------------------------------------------------
        btn_size=(80,50); play_pos=(w-190,h-70); stop_pos=(w-100,h-70)
        draw_button(frame,"▶",play_pos,btn_size); draw_button(frame,"■",stop_pos,btn_size)
        state['play_rect']=(*play_pos,*btn_size); state['stop_rect']=(*stop_pos,*btn_size)

        cv2.imshow(win,frame)

        # --- Mouse buton tıklama ---
        if state.pop('play_clicked',False) and song_path: pygame.mixer.music.play(-1); music_playing=True
        if state.pop('stop_clicked',False): pygame.mixer.music.stop(); music_playing=False

        key=cv2.waitKey(1)&0xFF
        if key==ord('q'): break
        elif key==ord('m'): break
        elif key==ord('s'): save_layout()
        elif key==ord('r'):
            for i,d in enumerate(DEFAULT_PADS):
                PADS[i].cx_pct,PADS[i].cy_pct,PADS[i].r_pct = d.cx_pct,d.cy_pct,d.r_pct
        elif key==ord('p') and song_path:
            if music_playing: pygame.mixer.music.pause(); music_playing=False
            else:
                pygame.mixer.music.unpause() if pygame.mixer.music.get_pos()!=-1 else pygame.mixer.music.play(-1)
                music_playing=True
        elif key==ord('k'): metro_on=not metro_on; next_tick=now_ms+50
        elif key==ord(']'):
            bpm=min(bpm+BPM_STEP,300); interval_ms=60000//bpm; next_tick=now_ms+interval_ms
        elif key==ord('['):
            bpm=max(bpm-BPM_STEP,20);  interval_ms=60000//bpm; next_tick=now_ms+interval_ms

    pygame.mixer.music.stop(); cap.release(); cv2.destroyWindow(win)
    return 'menu' if key==ord('m') else 'quit'

# ========= Ana Akış =========
def main():
    pygame.init()    
    sounds,metro_ch=init_audio(); selected_song=None
    while True:
        action,selected_song=show_main_menu(selected_song)
        if action=='quit': break
        elif action=='start':
            outcome=run_game(sounds,metro_ch,os.path.join(SONG_DIR,selected_song) if selected_song else None)
            if outcome=='quit': break
    cv2.destroyAllWindows(); print("Güle güle!")

if __name__=="__main__": main()
