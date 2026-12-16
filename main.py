import os
import sys
import time
import threading
import tkinter as tk
import numpy as np
import mss
import pyautogui
import keyboard
import sounddevice as sd
from PIL import Image
from rapidocr_onnxruntime import RapidOCR
import sherpa_onnx
import argostranslate.translate


def resource_path(rel):
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, rel)


os.environ["ARGOS_PACKAGES_DIR"] = resource_path("assets/argos/packages")

ocr = RapidOCR()

tts_en = sherpa_onnx.OfflineTts(
    sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                model=resource_path("assets/kokoro-en/model.onnx"),
                voices=resource_path("assets/kokoro-en/voices.bin"),
                tokens=resource_path("assets/kokoro-en/tokens.txt"),
                data_dir=resource_path("assets/kokoro-en/espeak-ng-data"),
            ),
            num_threads=4,
            provider="cpu",
        )
    )
)

tts_hi = sherpa_onnx.OfflineTts(
    sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                model=resource_path("assets/tts-hi/hi_IN-rohan-medium.onnx"),
                tokens=resource_path("assets/tts-hi/tokens.txt"),
                data_dir=resource_path("assets/tts-hi/espeak-ng-data"),
                length_scale=1.06,
            ),
            num_threads=4,
            provider="cpu",
        )
    )
)

translate_enabled = False
speak_lock = threading.Lock()


def has_japanese(text: str) -> bool:
    return any("\u3040" <= c <= "\u30ff" or "\u4e00" <= c <= "\u9faf" for c in text)


def has_devanagari(text: str) -> bool:
    return any("\u0900" <= c <= "\u097f" for c in text)


def translate_if_needed(text: str) -> str:
    if not translate_enabled:
        return text
    try:
        if has_japanese(text):
            en = argostranslate.translate.translate(text, "ja", "en")
            return argostranslate.translate.translate(en, "en", "hi")
        if not has_devanagari(text):
            return argostranslate.translate.translate(text, "en", "hi")
    except Exception:
        pass
    return text


def speak(text: str):
    if not text.strip():
        return
    engine = tts_hi if has_devanagari(text) else tts_en
    audio = engine.generate(text, sid=0, speed=1.0)
    samples = np.array(audio.samples, dtype=np.float32)
    with speak_lock:
        sd.stop()
        sd.play(samples, samplerate=audio.sample_rate)


def process_region(left: int, top: int, width: int, height: int):
    if width < 20 or height < 20:
        return
    with mss.mss() as sct:
        mon = {"left": left, "top": top, "width": width, "height": height}
        raw = sct.grab(mon)
        img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
        arr = np.array(img)

    result, _ = ocr(arr)
    del arr, img

    if not result:
        speak("No text found.")
        return

    lines = [item[1] for item in result if item[1].strip()]
    raw_text = " ".join(lines).strip()
    if not raw_text:
        speak("No text found.")
        return

    final_text = translate_if_needed(raw_text)
    speak(final_text)


def read_at_cursor():
    x, y = pyautogui.position()
    box_w, box_h = 460, 340
    left = max(0, x - box_w // 2)
    top = max(0, y - box_h // 2)
    threading.Thread(target=process_region, args=(left, top, box_w, box_h), daemon=True).start()


def stop_speech():
    sd.stop()


class FloatingBubbleApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.configure(bg="#0B131E")
        self.root.geometry("+30+220")

        self.expanded = False
        self.drag_x = 0
        self.drag_y = 0
        self.moved = False

        self.container = tk.Frame(self.root, bg="#0B131E", highlightbackground="#00E5FF", highlightthickness=2)
        self.container.pack()

        self.bubble_btn = tk.Label(
            self.container,
            text="ON",
            fg="#00E5FF",
            bg="#0B131E",
            font=("Segoe UI", 10, "bold"),
            width=4,
            height=2,
            cursor="fleur",
        )
        self.bubble_btn.pack(side=tk.LEFT, padx=2, pady=2)

        self.bar = tk.Frame(self.container, bg="#0B131E")

        self.btn_box = tk.Button(
            self.bar, text="BOX", bg="#00838F", fg="white", bd=0, padx=8, pady=4,
            font=("Segoe UI", 9, "bold"), command=self.open_drag_box
        )
        self.btn_box.pack(side=tk.LEFT, padx=2)

        self.btn_tr = tk.Button(
            self.bar, text="TR:OFF", bg="#1D3557", fg="white", bd=0, padx=8, pady=4,
            font=("Segoe UI", 9, "bold"), command=self.toggle_tr
        )
        self.btn_tr.pack(side=tk.LEFT, padx=2)

        self.btn_stop = tk.Button(
            self.bar, text="STOP", bg="#B71C1C", fg="white", bd=0, padx=8, pady=4,
            font=("Segoe UI", 9, "bold"), command=stop_speech
        )
        self.btn_stop.pack(side=tk.LEFT, padx=2)

        self.btn_exit = tk.Button(
            self.bar, text="X", bg="#37474F", fg="white", bd=0, padx=7, pady=4,
            font=("Segoe UI", 9, "bold"), command=self.quit_app
        )
        self.btn_exit.pack(side=tk.LEFT, padx=2)

        self.bubble_btn.bind("<ButtonPress-1>", self.on_press)
        self.bubble_btn.bind("<B1-Motion>", self.on_drag)
        self.bubble_btn.bind("<ButtonRelease-1>", self.on_release)

        keyboard.add_hotkey("alt+r", read_at_cursor)
        keyboard.add_hotkey("alt+d", lambda: self.root.after(0, self.open_drag_box))
        keyboard.add_hotkey("alt+t", lambda: self.root.after(0, self.toggle_tr))
        keyboard.add_hotkey("alt+x", stop_speech)

        threading.Thread(target=lambda: speak("Ready."), daemon=True).start()
        self.root.mainloop()

    def on_press(self, event):
        self.drag_x = event.x_root
        self.drag_y = event.y_root
        self.moved = False

    def on_drag(self, event):
        dx = event.x_root - self.drag_x
        dy = event.y_root - self.drag_y
        if abs(dx) > 4 or abs(dy) > 4:
            self.moved = True
        self.drag_x = event.x_root
        self.drag_y = event.y_root
        nx = self.root.winfo_x() + dx
        ny = self.root.winfo_y() + dy
        self.root.geometry(f"+{nx}+{ny}")

    def on_release(self, _event):
        if not self.moved:
            self.expanded = not self.expanded
            if self.expanded:
                self.bar.pack(side=tk.LEFT, padx=2)
            else:
                self.bar.pack_forget()

    def toggle_tr(self):
        global translate_enabled
        translate_enabled = not translate_enabled
        if translate_enabled:
            self.btn_tr.config(text="TR:ON", bg="#2E7D32")
            self.bubble_btn.config(text="ON\nTR", fg="#00E676")
        else:
            self.btn_tr.config(text="TR:OFF", bg="#1D3557")
            self.bubble_btn.config(text="ON", fg="#00E5FF")

    def open_drag_box(self):
        self.root.withdraw()
        overlay = tk.Toplevel()
        overlay.attributes("-fullscreen", True)
        overlay.attributes("-alpha", 0.25)
        overlay.attributes("-topmost", True)
        overlay.configure(bg="black")

        canvas = tk.Canvas(overlay, cursor="cross", bg="black", highlightthickness=0)
        canvas.pack(fill=tk.BOTH, expand=True)

        state = {"x0": 0, "y0": 0, "rect": None}

        def down(e):
            state["x0"], state["y0"] = e.x, e.y
            state["rect"] = canvas.create_rectangle(e.x, e.y, e.x, e.y, outline="#00E5FF", width=3)

        def move(e):
            if state["rect"]:
                canvas.coords(state["rect"], state["x0"], state["y0"], e.x, e.y)

        def up(e):
            x1, y1 = min(state["x0"], e.x), min(state["y0"], e.y)
            x2, y2 = max(state["x0"], e.x), max(state["y0"], e.y)
            overlay.destroy()
            self.root.deiconify()
            self.root.update()
            time.sleep(0.08)
            threading.Thread(
                target=process_region, args=(x1, y1, x2 - x1, y2 - y1), daemon=True
            ).start()

        def cancel(_e):
            overlay.destroy()
            self.root.deiconify()

        canvas.bind("<ButtonPress-1>", down)
        canvas.bind("<B1-Motion>", move)
        canvas.bind("<ButtonRelease-1>", up)
        overlay.bind("<Escape>", cancel)

    def quit_app(self):
        stop_speech()
        self.root.destroy()
        os._exit(0)


if __name__ == "__main__":
    FloatingBubbleApp()
