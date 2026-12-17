import os
import queue
import sys
import tempfile
import threading
import traceback
from pathlib import Path

# A windowed EXE has no console; libraries that print would crash without this.
LOG_FILE = Path(tempfile.gettempdir()) / "drumkit-splitter.log"
if sys.stdout is None or sys.stderr is None:
    sys.stdout = sys.stderr = open(LOG_FILE, "w", encoding="utf-8", buffering=1)

import engine


def selftest():
    """Run the whole pipeline on a short generated beat (used by GitHub Actions)."""
    import numpy as np
    t = np.arange(engine.SR * 4) / engine.SR
    beat = np.sin(2 * np.pi * 60 * t) * np.exp(-(t % 0.5) * 20)
    beat += np.random.default_rng(0).normal(0, 0.2, len(t)) * np.exp(-((t + 0.25) % 0.5) * 30)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "beat.wav"
        engine.save(src, np.stack([beat, beat], 1).astype("float32") * 0.5)
        out = engine.process(src, tmp, keep_all=True, use_cpu=True)
        missing = [n for n in engine.NAMES.values() if not (out / f"{n}.wav").exists()]
        assert not missing, f"missing stems: {missing}"
    print("SELFTEST OK")


def gui():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("Drum Kit Splitter")
    root.geometry("660x460")
    root.minsize(560, 380)
    frame = ttk.Frame(root, padding=14)
    frame.pack(fill="both", expand=True)
    frame.columnconfigure(1, weight=1)

    song = tk.StringVar()
    folder = tk.StringVar(value=str(Path.home() / "Music" / "DrumKitSplitter"))
    drums_only, best, keep_all, use_cpu = (tk.BooleanVar() for _ in range(4))
    messages = queue.Queue()

    def pick_song():
        path = filedialog.askopenfilename(
            filetypes=[("Audio", "*.wav *.mp3 *.flac *.ogg *.aif *.aiff")])
        if path:
            song.set(path)

    def pick_folder():
        path = filedialog.askdirectory()
        if path:
            folder.set(path)

    for row, (label, var, command) in enumerate(
            [("Song", song, pick_song), ("Save to", folder, pick_folder)]):
        ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", pady=4)
        ttk.Entry(frame, textvariable=var).grid(row=row, column=1, sticky="ew", padx=8)
        ttk.Button(frame, text="Browse", command=command).grid(row=row, column=2)

    options = [("My file is already drums only", drums_only),
               ("Best quality (about 2x slower kit split)", best),
               ("Also save silent pieces", keep_all),
               ("Use CPU only", use_cpu)]
    for i, (label, var) in enumerate(options):
        ttk.Checkbutton(frame, text=label, variable=var).grid(
            row=2 + i, column=1, sticky="w", padx=8)

    button = ttk.Button(frame, text="Separate")
    button.grid(row=6, column=1, pady=8)
    bar = ttk.Progressbar(frame, mode="indeterminate")
    bar.grid(row=7, column=0, columnspan=3, sticky="ew")
    box = tk.Text(frame, height=8, wrap="word", state="disabled")
    box.grid(row=8, column=0, columnspan=3, sticky="nsew", pady=(8, 0))
    frame.rowconfigure(8, weight=1)

    def work(args):
        try:
            out = engine.process(*args, log=lambda m: messages.put(("log", m)))
            messages.put(("done", out))
        except Exception as err:
            traceback.print_exc()
            messages.put(("error", str(err)))

    def start():
        if not Path(song.get()).is_file():
            messagebox.showwarning("Drum Kit Splitter", "Choose a song first.")
            return
        button.config(state="disabled")
        bar.start(12)
        args = (song.get(), folder.get(), drums_only.get(), best.get(),
                keep_all.get(), use_cpu.get())
        threading.Thread(target=work, args=(args,), daemon=True).start()

    def poll():
        while not messages.empty():
            kind, value = messages.get()
            if kind == "log":
                box.config(state="normal")
                box.insert("end", value + "\n")
                box.see("end")
                box.config(state="disabled")
                continue
            bar.stop()
            button.config(state="normal")
            if kind == "done":
                os.startfile(value) if hasattr(os, "startfile") else None
            else:
                messagebox.showerror("Drum Kit Splitter", f"{value}\n\nLog: {LOG_FILE}")
        root.after(100, poll)

    button.config(command=start)
    poll()
    root.mainloop()


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        gui()
