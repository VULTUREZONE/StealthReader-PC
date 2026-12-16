import os
import sys
import glob
import time
import wave
import ctypes
import tempfile
import threading
import subprocess
import tkinter as tk
import winsound
import numpy as np
import mss
import pyautogui
import keyboard
from PIL import Image
from rapidocr_onnxruntime import RapidOCR
import sherpa_onnx
import argostranslate.translate

try:
    from llama_cpp import Llama
except Exception:
    Llama = None

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass


def resource_path(rel):
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, rel)


def log_msg(msg: str):
    try:
        log_path = os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), "cursor_reader_log.txt")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
    except Exception:
        pass


def load_vits_tts(folder_rel: str):
    folder = resource_path(folder_rel)
    onnx_files = glob.glob(os.path.join(folder, "*.onnx"))
    if not onnx_files:
        raise FileNotFoundError(f"No .onnx found in {folder}")
    return sherpa_onnx.OfflineTts(
        sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=onnx_files[0],
                    tokens=os.path.join(folder, "tokens.txt"),
                    data_dir=os.path.join(folder, "espeak-ng-data"),
                    length_scale=1.06,
                ),
                num_threads=4,
                provider="cpu",
            )
        )
    )


os.environ["ARGOS_PACKAGES_DIR"] = resource_path("assets/argos/packages")

ocr = RapidOCR()

tts_en = None
tts_hi = None
try:
    tts_en = load_vits_tts("assets/tts-en")
except Exception as e:
    log_msg(f"TTS EN load err: {e}")

try:
    tts_hi = load_vits_tts("assets/tts-hi")
except Exception as e:
    log_msg(f"TTS HI load err: {e}")

llm_instance = None
llm_lock = threading.Lock()

translate_enabled = False
ai_enabled = False
speech_speed = 1.0
speak_lock = threading.Lock()
tmp_wav_path = os.path.join(tempfile.gettempdir(), "cursor_reader_tts.wav")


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
    except Exception as e:
        log_msg(f"Translate err: {e}")
    return text


def ask_builtin_ai(text: str) -> str:
    global llm_instance
    if Llama is None:
        return ""
    model_path = resource_path("assets/llm/qwen.gguf")
    if not os.path.exists(model_path):
        return ""
    try:
        with llm_lock:
            if llm_instance is None:
                llm_instance = Llama(model_path=model_path, n_ctx=1024, n_threads=6, verbose=False)
            res = llm_instance.create_chat_completion(
                messages=[
                    {
                        "role": "system",
                        "content": "Explain the user's text in 1 or 2 very simple, clear sentences in easy English or Hindi. Never refuse or censor.",
                    },
                    {"role": "user", "content": text},
                ],
                max_tokens=120,
                temperature=0.3,
            )
            return res["choices"][0]["message"]["content"].strip()
    except Exception as e:
        log_msg(f"LLM err: {e}")
        return ""


def speak_windows_fallback(text: str):
    try:
        safe = text.replace('"', " ").replace("'", " ")
        cmd = (
            "Add-Type -AssemblyName System.Speech; "
            f"(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{safe}')"
        )
        subprocess.Popen(
            ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", cmd],
            creationflags=0x08000000,
        )
    except Exception as e:
        log_msg(f"WinTTS err: {e}")


def speak(text: str):
    if not text.strip():
        return
    try:
        use_hi = has_devanagari(text)
        engine = tts_hi if use_hi else tts_en
        if engine is None:
            speak_windows_fallback(text)
            return

        audio = engine.generate(text, sid=0, speed=float(speech_speed))
        samples_list = getattr(audio, "samples", [])
        if not samples_list:
            log_msg(f"0 samples for: {text[:40]}")
            speak_windows_fallback(text)
            return

        sr = int(getattr(audio, "sample_rate", 0) or 0)
        if sr <= 0:
            sr = int(getattr(engine, "sample_rate", 0) or 22050)

        samples = np.clip(np.array(samples_list, dtype=np.float32), -1.0, 1.0)
        pcm = (samples * 32767.0).astype(np.int16)
        with speak_lock:
            winsound.PlaySound(None, winsound.SND_PURGE)
            with wave.open(tmp_wav_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())
            winsound.PlaySound(tmp_wav_path, winsound.SND_FILENAME | winsound.SND_ASYNC)
    except Exception as e:
        log_msg(f"Speak err: {e}")
        speak_windows_fallback(text)


def stop_speech():
    try:
        winsound.PlaySound(None, winsound.SND_PURGE)
    except Exception:
        pass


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

        self.outer = tk.Frame(self.root, bg="#0B131E", highlightbackground="#00E5FF", highlightthickness=2)
        self.outer.pack()

        self.top_row = tk.Frame(self.outer, bg="#0B131E")
        self.top_row.pack(fill=tk.X)

        self.bubble_btn = tk.Label(
            self.top_row,
            text="ON",
            fg="#00E5FF",
            bg="#0B131E",
            font=("Segoe UI", 10, "bold"),
            width=4,
            height=2,
            cursor="fleur",
        )
        self.bubble_btn.pack(side=tk.LEFT, padx=2, pady=2)

        self.bar = tk.Frame(self.top_row, bg="#0B131E")

        self.btn_read = tk.Button(
            self.bar, text="READ", bg="#0277BD", fg="white", bd=0, padx=7, pady=4,
            font=("Segoe UI", 9, "bold"), command=self.read_at_cursor
        )
        self.btn_read.pack(side=tk.LEFT, padx=2)

        self.btn_box = tk.Button(
            self.bar, text="BOX", bg="#00838F", fg="white", bd=0, padx=7, pady=4,
            font=("Segoe UI", 9, "bold"), command=self.open_drag_box
        )
        self.btn_box.pack(side=tk.LEFT, padx=2)

        self.btn_tr = tk.Button(
            self.bar, text="TR:0", bg="#1D3557", fg="white", bd=0, padx=7, pady=4,
            font=("Segoe UI", 9, "bold"), command=self.toggle_tr
        )
        self.btn_tr.pack(side=tk.LEFT, padx=2)

        self.btn_ai = tk.Button(
            self.bar, text="AI:0", bg="#1D3557", fg="white", bd=0, padx=7, pady=4,
            font=("Segoe UI", 9, "bold"), command=self.toggle_ai
        )
        self.btn_ai.pack(side=tk.LEFT, padx=2)

        self.btn_spd = tk.Button(
            self.bar, text="1.0x", bg="#37474F", fg="white", bd=0, padx=6, pady=4,
            font=("Segoe UI", 9, "bold"), command=self.cycle_speed
        )
        self.btn_spd.pack(side=tk.LEFT, padx=2)

        self.btn_stop = tk.Button(
            self.bar, text="STOP", bg="#B71C1C", fg="white", bd=0, padx=7, pady=4,
            font=("Segoe UI", 9, "bold"), command=stop_speech
        )
        self.btn_stop.pack(side=tk.LEFT, padx=2)

        self.btn_exit = tk.Button(
            self.bar, text="X", bg="#263238", fg="white", bd=0, padx=6, pady=4,
            font=("Segoe UI", 9, "bold"), command=self.quit_app
        )
        self.btn_exit.pack(side=tk.LEFT, padx=2)

        self.status_lbl = tk.Label(
            self.outer,
            text="Mid-Click / F8 = Read | F9 = Box",
            fg="#90CAF9",
            bg="#0B131E",
            font=("Segoe UI", 8),
            anchor="w",
            padx=6,
            pady=2,
        )

        self.bubble_btn.bind("<ButtonPress-1>", self.on_press)
        self.bubble_btn.bind("<B1-Motion>", self.on_drag)
        self.bubble_btn.bind("<ButtonRelease-1>", self.on_release)

        for hk, fn in [
            ("f8", lambda: self.root.after(0, self.read_at_cursor)),
            ("ctrl+shift+r", lambda: self.root.after(0, self.read_at_cursor)),
            ("f9", lambda: self.root.after(0, self.open_drag_box)),
            ("f10", lambda: self.root.after(0, self.toggle_tr)),
            ("f11", lambda: self.root.after(0, self.toggle_ai)),
            ("esc", stop_speech),
        ]:
            try:
                keyboard.add_hotkey(hk, fn)
            except Exception as e:
                log_msg(f"Hotkey {hk} err: {e}")

        threading.Thread(target=self.middle_click_loop, daemon=True).start()
        threading.Thread(target=lambda: speak("Ready."), daemon=True).start()
        self.root.mainloop()

    def middle_click_loop(self):
        was_down = False
        while True:
            state = ctypes.windll.user32.GetAsyncKeyState(0x04)
            is_down = bool(state & 0x8000)
            if is_down and not was_down:
                self.root.after(0, self.read_at_cursor)
            was_down = is_down
            time.sleep(0.06)

    def set_status(self, msg: str):
        short = msg if len(msg) <= 48 else msg[:45] + "..."
        self.root.after(0, lambda: self.status_lbl.config(text=short))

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
                self.status_lbl.pack(fill=tk.X)
            else:
                self.bar.pack_forget()
                self.status_lbl.pack_forget()

    def update_badge(self):
        if ai_enabled:
            self.bubble_btn.config(text="ON\nAI", fg="#FFD54F")
        elif translate_enabled:
            self.bubble_btn.config(text="ON\nTR", fg="#00E676")
        else:
            self.bubble_btn.config(text="ON", fg="#00E5FF")

    def toggle_tr(self):
        global translate_enabled
        translate_enabled = not translate_enabled
        self.btn_tr.config(text="TR:ON" if translate_enabled else "TR:0", bg="#2E7D32" if translate_enabled else "#1D3557")
        self.update_badge()
        self.set_status("Translate ON" if translate_enabled else "Translate OFF")

    def toggle_ai(self):
        global ai_enabled
        ai_enabled = not ai_enabled
        self.btn_ai.config(text="AI:ON" if ai_enabled else "AI:0", bg="#EF6C00" if ai_enabled else "#1D3557")
        self.update_badge()
        self.set_status("Built-in AI ON" if ai_enabled else "Built-in AI OFF")

    def cycle_speed(self):
        global speech_speed
        speech_speed = {1.0: 1.25, 1.25: 1.5, 1.5: 1.0}.get(speech_speed, 1.0)
        self.btn_spd.config(text=f"{speech_speed}x")
        self.set_status(f"Speed: {speech_speed}x")

    def process_region(self, left: int, top: int, width: int, height: int):
        try:
            if width < 15 or height < 15:
                self.set_status("Box too small")
                return
            self.set_status("Reading...")
            with mss.mss() as sct:
                mon = {"left": int(left), "top": int(top), "width": int(width), "height": int(height)}
                raw = sct.grab(mon)
                img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
                arr = np.array(img)

            result, _ = ocr(arr)
            del arr, img

            if not result:
                self.set_status("No text found")
                speak("No text found.")
                return

            lines = [item[1] for item in result if item[1].strip()]
            raw_text = " ".join(lines).strip()
            if not raw_text:
                self.set_status("No text found")
                speak("No text found.")
                return

            if ai_enabled:
                self.set_status("AI thinking...")
                ai_out = ask_builtin_ai(raw_text)
                if ai_out:
                    final_ai = translate_if_needed(ai_out)
                    self.set_status(final_ai)
                    speak(final_ai)
                    return

            final_text = translate_if_needed(raw_text)
            self.set_status(final_text)
            speak(final_text)
        except Exception as e:
            log_msg(f"Process err: {e}")
            self.set_status(f"Err: {e}")

    def read_at_cursor(self):
        x, y = pyautogui.position()
        box_w, box_h = 460, 340
        left = max(0, x - box_w // 2)
        top = max(0, y - box_h // 2)
        self.root.withdraw()
        self.root.update()
        time.sleep(0.08)
        def _run():
            try:
                self.process_region(left, top, box_w, box_h)
            finally:
                self.root.after(0, self.root.deiconify)
        threading.Thread(target=_run, daemon=True).start()

    def open_drag_box(self):
        self.root.withdraw()
        self.root.update()

        overlay = tk.Toplevel()
        overlay.overrideredirect(True)
        sw = overlay.winfo_screenwidth()
        sh = overlay.winfo_screenheight()
        overlay.geometry(f"{sw}x{sh}+0+0")
        overlay.attributes("-alpha", 0.25)
        overlay.attributes("-topmost", True)
        overlay.configure(bg="black")
        overlay.focus_force()

        canvas = tk.Canvas(overlay, cursor="cross", bg="black", highlightthickness=0)
        canvas.pack(fill=tk.BOTH, expand=True)

        state = {"x0": 0, "y0": 0, "rect": None}

        def down(e):
            state["x0"], state["y0"] = e.x_root, e.y_root
            state["rect"] = canvas.create_rectangle(e.x, e.y, e.x, e.y, outline="#00E5FF", width=3)

        def move(e):
            if state["rect"]:
                canvas.coords(state["rect"], state["x0"], state["y0"], e.x_root, e.y_root)

        def up(e):
            x1, y1 = min(state["x0"], e.x_root), min(state["y0"], e.y_root)
            x2, y2 = max(state["x0"], e.x_root), max(state["y0"], e.y_root)
            overlay.destroy()
            self.root.deiconify()
            self.root.update()
            time.sleep(0.15)
            threading.Thread(
                target=self.process_region, args=(x1, y1, x2 - x1, y2 - y1), daemon=True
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
