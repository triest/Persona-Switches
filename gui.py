import base64
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
PYTHON = Path(sys.executable).with_name("python.exe")
DLL_DEFAULT = r"N:\Comfy-Desktop\ComfyUI-Installs\FromGrock\ComfyUI\.venv\Lib\site-packages\torch\lib"
VIDEO_TYPES = [("Видео", "*.mp4 *.mkv *.mov *.avi *.webm"), ("Все файлы", "*.*")]
EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm"}
NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Замена персонажа • GPU")
        self.geometry("1040x780")
        self.minsize(820, 650)
        self.events = queue.Queue()
        self.process = None
        self.running = False
        self.cancelled = threading.Event()
        self.cache = tempfile.TemporaryDirectory(prefix="character_swap_")
        self.selected = []
        self.crops = []
        self.crop_selection = set()
        self.page = 0
        self.images = []
        self.mode = tk.StringVar(value="file")
        self.input = tk.StringVar()
        self.output = tk.StringVar()
        self.reference = tk.StringVar(value=str(ROOT / "snape_reference.jpg"))
        self.mask = tk.StringVar(value=str(ROOT / "snape_head_mask.png"))
        self.dll = tk.StringVar(value=os.environ.get("SWAP_CUDA_DLL_DIR", DLL_DEFAULT))
        self.style_choice = tk.StringVar(value="Вся голова с фото")
        self.threshold = tk.StringVar(value="0.4")
        self.interval = tk.StringVar(value="20")
        self.preview = tk.BooleanVar(value=False)
        self.seconds = tk.StringVar(value="10")
        self.status = tk.StringVar(value="Готово к работе")
        self.progress = tk.DoubleVar(value=0)
        self.make_style()
        self.build()
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.after(100, self.poll)

    def make_style(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        bg, panel, fg, accent = "#171b24", "#232936", "#e7ebf3", "#4679df"
        self.configure(background=bg)
        style.configure(".", background=bg, foreground=fg, font=("Segoe UI", 10))
        style.configure("TFrame", background=bg)
        style.configure("TLabel", background=bg, foreground=fg)
        style.configure("Muted.TLabel", foreground="#a5b0c2")
        style.configure("Title.TLabel", font=("Segoe UI Semibold", 21))
        style.configure("TButton", background=panel, padding=(12, 7))
        style.map("TButton", background=[("active", "#343e50"), ("disabled", bg)])
        style.configure("Accent.TButton", background=accent, foreground="white",
                        font=("Segoe UI Semibold", 11), padding=(18, 9))
        style.map("Accent.TButton", background=[("active", "#588cf3"), ("disabled", panel)])
        style.configure("TEntry", fieldbackground=panel, foreground=fg, insertcolor=fg)
        style.configure("TCombobox", fieldbackground=panel, foreground=fg)
        style.map("TCombobox", fieldbackground=[("readonly", panel)], foreground=[("readonly", fg)])
        style.configure("TNotebook", background=bg, borderwidth=0)
        style.configure("TNotebook.Tab", background=panel, padding=(18, 9))
        style.map("TNotebook.Tab", background=[("selected", accent)], foreground=[("selected", "white")])
        style.configure("Horizontal.TProgressbar", background=accent, troughcolor=panel)

    def build(self):
        outer = ttk.Frame(self, padding=18)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="Замена персонажа", style="Title.TLabel").pack(anchor="w")
        ttk.Label(outer, text="Локальная обработка на NVIDIA GPU", style="Muted.TLabel").pack(anchor="w", pady=(0, 14))
        self.tabs = ttk.Notebook(outer)
        self.tabs.pack(fill="both", expand=True)
        settings = ttk.Frame(self.tabs, padding=15)
        gallery = ttk.Frame(self.tabs, padding=12)
        self.tabs.add(settings, text="Настройки")
        self.tabs.add(gallery, text="Выбор по кадрам")
        settings.columnconfigure(1, weight=1)
        row = ttk.Frame(settings)
        row.grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 10))
        ttk.Radiobutton(row, text="Один ролик", variable=self.mode, value="file",
                        command=self.mode_changed).pack(side="left", padx=(0, 18))
        ttk.Radiobutton(row, text="Папка с сериями", variable=self.mode, value="folder",
                        command=self.mode_changed).pack(side="left")
        self.path_row(settings, 1, "Источник", self.input, self.pick_input)
        self.path_row(settings, 2, "Результат", self.output, self.pick_output)
        self.path_row(settings, 3, "Фото Снейпа", self.reference, lambda: self.pick_image(self.reference))
        self.path_row(settings, 4, "Маска головы", self.mask, lambda: self.pick_image(self.mask))
        ttk.Label(settings, text="Режим").grid(row=5, column=0, sticky="w", pady=6)
        ttk.Combobox(settings, textvariable=self.style_choice, state="readonly",
                     values=["Вся голова с фото", "Лицо и волосы с мимикой", "Только лицо"]
                     ).grid(row=5, column=1, columnspan=2, sticky="ew", pady=6)
        opts = ttk.Frame(settings)
        opts.grid(row=6, column=0, columnspan=3, sticky="ew", pady=6)
        ttk.Label(opts, text="Порог сходства").pack(side="left")
        ttk.Entry(opts, textvariable=self.threshold, width=6).pack(side="left", padx=(8, 22))
        ttk.Checkbutton(opts, text="Проба, секунд", variable=self.preview).pack(side="left")
        ttk.Entry(opts, textvariable=self.seconds, width=6).pack(side="left", padx=8)
        ttk.Separator(settings).grid(row=7, column=0, columnspan=3, sticky="ew", pady=10)
        ttk.Label(settings, text="Эталоны заменяемого персонажа").grid(row=8, column=0, columnspan=2, sticky="w")
        buttons = ttk.Frame(settings)
        buttons.grid(row=9, column=0, columnspan=3, sticky="w", pady=6)
        ttk.Button(buttons, text="Найти по кадрам", command=self.scan).pack(side="left", padx=(0, 6))
        ttk.Button(buttons, text="Добавить фото", command=self.add_files).pack(side="left", padx=6)
        ttk.Button(buttons, text="Удалить", command=self.remove_targets).pack(side="left", padx=6)
        self.target_list = tk.Listbox(settings, height=4, bg="#232936", fg="#e7ebf3",
                                      selectbackground="#4679df", borderwidth=0,
                                      highlightthickness=0, font=("Segoe UI", 10))
        self.target_list.grid(row=10, column=0, columnspan=3, sticky="nsew")
        settings.rowconfigure(10, weight=1)
        advanced = ttk.Frame(settings)
        advanced.grid(row=11, column=0, columnspan=3, sticky="ew", pady=(10, 0))
        ttk.Label(advanced, text="CUDA DLL", style="Muted.TLabel").pack(side="left", padx=(0, 8))
        ttk.Entry(advanced, textvariable=self.dll).pack(side="left", fill="x", expand=True)
        ttk.Button(advanced, text="…", width=3, command=self.pick_dll).pack(side="left", padx=(6, 0))
        ttk.Label(gallery, text="Отметьте кадры одного персонажа и добавьте их в эталоны.",
                  style="Muted.TLabel").pack(anchor="w", pady=(0, 8))
        gallery_tools = ttk.Frame(gallery)
        gallery_tools.pack(fill="x")
        ttk.Button(gallery_tools, text="Найти кадры", command=self.scan).pack(side="left")
        ttk.Button(gallery_tools, text="Другой ролик", command=self.scan_other).pack(side="left", padx=(6, 0))
        ttk.Label(gallery_tools, text="Интервал, сек").pack(side="left", padx=(14, 5))
        ttk.Entry(gallery_tools, textvariable=self.interval, width=5).pack(side="left")
        ttk.Button(gallery_tools, text="Добавить выбранные", command=self.add_crops).pack(side="right")
        nav = ttk.Frame(gallery)
        nav.pack(side="bottom", fill="x", pady=(8, 0))
        ttk.Button(nav, text="←", width=4, command=lambda: self.change_page(-1)).pack(side="left")
        self.page_label = ttk.Label(nav, text="Страница 0 / 0")
        self.page_label.pack(side="left", padx=10)
        ttk.Button(nav, text="→", width=4, command=lambda: self.change_page(1)).pack(side="left")
        holder = ttk.Frame(gallery)
        holder.pack(fill="both", expand=True, pady=8)
        self.canvas = tk.Canvas(holder, bg="#171b24", highlightthickness=0)
        scrollbar = ttk.Scrollbar(holder, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.grid = ttk.Frame(self.canvas)
        self.canvas.create_window((0, 0), window=self.grid, anchor="nw")
        self.grid.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        bottom = ttk.Frame(outer)
        bottom.pack(fill="x", pady=(12, 0))
        ttk.Label(bottom, textvariable=self.status).pack(anchor="w")
        ttk.Progressbar(bottom, variable=self.progress, maximum=100).pack(fill="x", pady=6)
        actions = ttk.Frame(bottom)
        actions.pack(fill="x")
        self.start_button = ttk.Button(actions, text="Запустить замену", style="Accent.TButton",
                                       command=self.start)
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(actions, text="Остановить", command=self.stop, state="disabled")
        self.stop_button.pack(side="left", padx=8)
        self.log = tk.Text(bottom, height=3, bg="#10141c", fg="#b7c5d9", borderwidth=0,
                           font=("Consolas", 9), state="disabled", wrap="word")
        self.log.pack(fill="x", pady=(8, 0))

    def path_row(self, parent, row, label, var, command):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=5)
        ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky="ew", pady=5)
        ttk.Button(parent, text="Обзор", command=command).grid(row=row, column=2, padx=(8, 0), pady=5)

    def mode_changed(self):
        self.input.set("")
        self.output.set("")

    def pick_input(self):
        p = filedialog.askdirectory() if self.mode.get() == "folder" else filedialog.askopenfilename(filetypes=VIDEO_TYPES)
        if p:
            self.input.set(p)

    def pick_output(self):
        p = (filedialog.askdirectory() if self.mode.get() == "folder" else
             filedialog.asksaveasfilename(defaultextension=".mp4", filetypes=[("MP4", "*.mp4")]))
        if p:
            self.output.set(p)

    def pick_image(self, var):
        p = filedialog.askopenfilename(filetypes=[("Изображения", "*.jpg *.jpeg *.png *.webp"), ("Все файлы", "*.*")])
        if p:
            var.set(p)

    def pick_dll(self):
        p = filedialog.askdirectory()
        if p:
            self.dll.set(p)

    def refresh_targets(self):
        self.target_list.delete(0, "end")
        for path in self.selected:
            self.target_list.insert("end", str(path))

    def add_files(self):
        for p in filedialog.askopenfilenames(filetypes=[("Изображения", "*.jpg *.jpeg *.png *.webp")]):
            path = Path(p)
            if path not in self.selected:
                self.selected.append(path)
        self.refresh_targets()

    def remove_targets(self):
        for index in reversed(self.target_list.curselection()):
            del self.selected[index]
        self.refresh_targets()

    def environment(self):
        env = os.environ.copy()
        env["SWAP_CUDA_DLL_DIR"] = self.dll.get().strip()
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        return env

    def write_log(self, line):
        self.log.configure(state="normal")
        self.log.insert("end", line + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def set_busy(self, busy):
        self.running = busy
        self.start_button.configure(state="disabled" if busy else "normal")
        self.stop_button.configure(state="normal" if busy else "disabled")
        if busy:
            self.cancelled.clear()
            self.progress.set(0)

    def execute(self, commands, kind, extra=None):
        if self.running:
            return
        env = self.environment()
        self.job_kind = kind
        self.cancel_file = Path(self.cache.name) / "cancel"
        self.cancel_file.unlink(missing_ok=True)
        self.set_busy(True)
        self.status.set("Поиск лиц…" if kind == "scan" else "Загрузка моделей…")

        def worker():
            try:
                for number, command in enumerate(commands):
                    if self.cancelled.is_set():
                        break
                    self.events.put(("job", (number, len(commands))))
                    self.process = subprocess.Popen(
                        command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                        errors="replace", creationflags=NO_WINDOW)
                    for line in self.process.stdout:
                        self.events.put(("line", line.strip()))
                    code = self.process.wait()
                    self.process = None
                    if code and not self.cancelled.is_set():
                        raise RuntimeError(f"Процесс завершился с кодом {code}")
                self.events.put(("done", (kind, extra, self.cancelled.is_set())))
            except Exception as exc:
                self.events.put(("error", str(exc)))
        threading.Thread(target=worker, daemon=True).start()

    def input_files(self):
        if not self.input.get().strip():
            return []
        path = Path(self.input.get().strip()).expanduser()
        if self.mode.get() == "folder":
            return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
        return [path] if path.is_file() else []

    def scan_other(self):
        source = filedialog.askopenfilename(filetypes=VIDEO_TYPES)
        if source:
            self.scan(source)

    def scan(self, source=None):
        if self.running:
            return
        try:
            files = [Path(source)] if source else self.input_files()
            if not files:
                raise ValueError("Сначала выберите видео или папку с сериями.")
            interval = float(self.interval.get().replace(",", "."))
            if interval <= 0:
                raise ValueError("Интервал должен быть больше нуля.")
        except (ValueError, OSError) as exc:
            messagebox.showerror("Выбор кадров", str(exc))
            return
        folder = Path(self.cache.name) / str(len(list(Path(self.cache.name).iterdir())))
        folder.mkdir()
        self.tabs.select(1)
        self.execute([[str(PYTHON), str(ROOT / "inspect_faces.py"), "--input", str(files[0].resolve()),
                       "--out", str(folder), "--interval", str(interval), "--max-samples", "1000"]],
                     "scan", folder)

    def show_gallery(self, folder):
        self.crops = sorted(folder.glob("face_*.jpg"))
        self.crop_selection.clear()
        self.page = 0
        self.render_page()
        self.tabs.select(1)
        if not self.crops:
            self.status.set("Лица не найдены. Уменьшите интервал или выберите другое видео.")

    def change_page(self, delta):
        pages = max(1, (len(self.crops) + 29) // 30)
        self.page = max(0, min(pages-1, self.page + delta))
        self.render_page()

    def render_page(self):
        for child in self.grid.winfo_children():
            child.destroy()
        self.images.clear()
        pages = max(1, (len(self.crops) + 29) // 30)
        self.page_label.configure(text=f"{self.page+1} / {pages}" if self.crops else "0 / 0")
        for i, path in enumerate(self.crops[self.page*30:(self.page+1)*30]):
            image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                continue
            h, w = image.shape[:2]
            scale = min(112/w, 112/h)
            thumb = cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))))
            _, data = cv2.imencode(".png", thumb)
            photo = tk.PhotoImage(data=base64.b64encode(data.tobytes()))
            self.images.append(photo)
            var = tk.BooleanVar(value=path in self.crop_selection)
            def toggle(p=path, v=var):
                if v.get():
                    self.crop_selection.add(p)
                else:
                    self.crop_selection.discard(p)
            button = ttk.Checkbutton(self.grid, text=path.stem, image=photo, compound="top",
                                     variable=var, command=toggle)
            button.image = photo
            button.grid(row=i//5, column=i%5, padx=8, pady=8, sticky="n")
        self.canvas.yview_moveto(0)

    def add_crops(self):
        for path in sorted(self.crop_selection):
            if path not in self.selected:
                self.selected.append(path)
        self.refresh_targets()
        self.tabs.select(0)
        self.status.set(f"Добавлено эталонов: {len(self.selected)}")

    def start(self):
        if self.running:
            return
        try:
            files = self.input_files()
            if not files or not self.output.get().strip():
                raise ValueError("Укажите источник и результат.")
            if not self.selected:
                raise ValueError("Добавьте хотя бы один эталон заменяемого персонажа.")
            if not Path(self.reference.get()).is_file():
                raise ValueError("Фото Снейпа не найдено.")
            style = self.style_choice.get()
            if style != "Только лицо" and not Path(self.mask.get()).is_file():
                raise ValueError("Маска головы не найдена.")
            if not Path(self.dll.get()).is_dir():
                raise ValueError("Папка CUDA DLL не найдена.")
            threshold = float(self.threshold.get().replace(",", "."))
            if not -1 <= threshold <= 1:
                raise ValueError("Порог должен быть от −1 до 1.")
            seconds = float(self.seconds.get().replace(",", ".")) if self.preview.get() else None
            if seconds is not None and seconds <= 0:
                raise ValueError("Длительность пробы должна быть больше нуля.")
            out = Path(self.output.get()).expanduser().resolve()
            if self.mode.get() == "folder":
                if out == Path(self.input.get()).resolve():
                    raise ValueError("Выберите отдельную папку результата.")
                out.mkdir(parents=True, exist_ok=True)
            commands = []
            for file in files:
                dest = out / (file.stem + "_replaced.mp4") if self.mode.get() == "folder" else out
                if dest.exists():
                    raise ValueError(f"Результат уже существует: {dest}")
                command = [str(PYTHON), str(ROOT / "swap_video.py"), "--cuda", "--progress",
                           "--input", str(file.resolve()), "--reference", str(Path(self.reference.get()).resolve()),
                           "--output", str(dest), "--threshold", str(threshold),
                           "--cancel-file", str(Path(self.cache.name) / "cancel")]
                for target in self.selected:
                    command.extend(["--target-reference", str(target.resolve())])
                if style != "Только лицо":
                    command.extend(["--head-mask", str(Path(self.mask.get()).resolve()),
                                    "--head-style", "animated" if style == "Лицо и волосы с мимикой" else "photo"])
                if seconds:
                    command.extend(["--seconds", str(seconds)])
                commands.append(command)
            self.execute(commands, "process")
        except (ValueError, OSError) as exc:
            messagebox.showerror("Настройки", str(exc))

    def stop(self):
        if not self.running:
            return
        self.cancelled.set()
        self.status.set("Остановка…")
        if getattr(self, "job_kind", None) == "process":
            self.cancel_file.touch()
            return
        proc = self.process
        if proc and proc.poll() is None:
            if os.name == "nt":
                subprocess.Popen(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                                 creationflags=NO_WINDOW, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                proc.terminate()

    def poll(self):
        try:
            while True:
                kind, data = self.events.get_nowait()
                if kind == "job":
                    self.job_number, self.job_total = data
                elif kind == "line":
                    if data.startswith("PROGRESS "):
                        parts = data.split()
                        if len(parts) == 4:
                            count, total, changed = map(int, parts[1:])
                            fraction = min(1, count/total) if total > 0 else 0
                            self.progress.set(100*(getattr(self, "job_number", 0)+fraction)/getattr(self, "job_total", 1))
                            self.status.set(f"Кадры {count}/{total} · заменено {changed}")
                    elif data:
                        self.write_log(data)
                elif kind == "done":
                    job, extra, cancelled = data
                    self.set_busy(False)
                    self.status.set("Остановлено" if cancelled else "Готово")
                    if not cancelled:
                        self.progress.set(100)
                        if job == "scan":
                            self.show_gallery(extra)
                elif kind == "error":
                    self.set_busy(False)
                    self.status.set("Ошибка")
                    self.write_log(data)
                    messagebox.showerror("Ошибка обработки", data)
        except queue.Empty:
            pass
        self.after(100, self.poll)

    def close(self):
        if self.running:
            if not messagebox.askyesno("Закрыть", "Остановить обработку и закрыть окно?"):
                return
            self.stop()
            self.after(200, self.close_when_stopped)
            return
        self.destroy()

    def close_when_stopped(self):
        if self.running:
            self.after(200, self.close_when_stopped)
        else:
            self.destroy()


if __name__ == "__main__":
    App().mainloop()
