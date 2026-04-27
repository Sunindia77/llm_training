"""
Desktop GUI for interactive text generation with the trained GPT model.

Layout:
    Left panel  – model loading, prompt input, generation parameters
    Right panel – scrollable output area, stats bar, action buttons

Run:
    cd llm_training
    python scripts/gui.py
    python scripts/gui.py --checkpoint models/checkpoints/best_model.pt
"""

from __future__ import annotations

import sys, os, queue, threading, time, argparse
sys.path.insert(0, os.path.dirname(__file__))

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from pathlib import Path

from inference import InferenceEngine


# ── Colour palette (VS-Code Dark+) ───────────────────────────────────────────
C = {
    "bg":          "#1e1e1e",
    "bg2":         "#252526",
    "bg3":         "#2d2d30",
    "border":      "#3f3f46",
    "fg":          "#d4d4d4",
    "fg_dim":      "#808080",
    "accent":      "#0e639c",
    "accent_hov":  "#1177bb",
    "prompt":      "#9cdcfe",
    "generated":   "#b5cea8",
    "error":       "#f44747",
    "success":     "#4ec9b0",
    "btn_stop":    "#c72e2e",
    "btn_clear":   "#3a3a3c",
}

FONT_MONO  = ("Consolas", 11)
FONT_UI    = ("Segoe UI", 10)
FONT_SMALL = ("Segoe UI", 9)
FONT_TITLE = ("Segoe UI", 10, "bold")

PRESETS = {
    "Balanced":   dict(temperature=0.8,  top_k=50,  top_p=0.9,  use_sampling=True),
    "Creative":   dict(temperature=1.2,  top_k=0,   top_p=0.95, use_sampling=True),
    "Focused":    dict(temperature=0.5,  top_k=20,  top_p=0.8,  use_sampling=True),
    "Greedy":     dict(temperature=1.0,  top_k=1,   top_p=1.0,  use_sampling=False),
    "Nucleus 0.9":dict(temperature=1.0,  top_k=0,   top_p=0.9,  use_sampling=True),
}


# ── Styled widget helpers ─────────────────────────────────────────────────────

def _label(parent, text, font=FONT_UI, fg=C["fg"], **kw):
    return tk.Label(parent, text=text, font=font,
                    bg=C["bg2"], fg=fg, **kw)

def _frame(parent, bg=C["bg2"], **kw):
    return tk.Frame(parent, bg=bg, **kw)

def _separator(parent, orient="horizontal"):
    return ttk.Separator(parent, orient=orient)

def _entry(parent, textvariable=None, width=30, **kw):
    e = tk.Entry(parent, textvariable=textvariable, width=width,
                 bg=C["bg3"], fg=C["fg"], insertbackground=C["fg"],
                 relief="flat", font=FONT_UI,
                 highlightthickness=1, highlightcolor=C["border"],
                 highlightbackground=C["border"], **kw)
    return e

def _button(parent, text, command, bg=C["accent"], fg="white",
            width=10, **kw):
    b = tk.Button(parent, text=text, command=command,
                  bg=bg, fg=fg, activebackground=C["accent_hov"],
                  activeforeground="white", relief="flat",
                  font=FONT_UI, width=width, cursor="hand2", **kw)
    return b

def _scale(parent, variable, from_, to, resolution=0.01, length=180,
           label="", **kw):
    f = _frame(parent)
    tk.Label(f, text=label, bg=C["bg2"], fg=C["fg_dim"],
             font=FONT_SMALL, width=12, anchor="w").pack(side="left")
    val_lbl = tk.Label(f, textvariable=variable,
                       bg=C["bg2"], fg=C["fg"], font=FONT_SMALL, width=6)
    val_lbl.pack(side="right")
    s = tk.Scale(
        f, variable=variable, from_=from_, to=to,
        resolution=resolution, orient="horizontal",
        length=length, bg=C["bg2"], fg=C["fg"],
        troughcolor=C["bg3"], highlightthickness=0,
        sliderrelief="flat", showvalue=False, **kw
    )
    s.pack(side="left", fill="x", expand=True, padx=4)
    return f, s


# ── Main application ──────────────────────────────────────────────────────────

class GeneratorApp(tk.Tk):

    def __init__(self, initial_checkpoint: str = ""):
        super().__init__()
        self.title("GPT Text Generator")
        self.geometry("1100x720")
        self.minsize(860, 580)
        self.configure(bg=C["bg"])

        # Style ttk widgets
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TSeparator", background=C["border"])
        style.configure("TCombobox",
                        fieldbackground=C["bg3"], background=C["bg3"],
                        foreground=C["fg"], selectbackground=C["bg3"])
        style.map("TCombobox", fieldbackground=[("readonly", C["bg3"])])

        self._engine    = InferenceEngine()
        self._gen_thread: threading.Thread | None = None
        self._stop_evt  = threading.Event()
        self._token_q:  queue.Queue[tuple[str, bool] | None] = queue.Queue()
        self._t_start   = 0.0
        self._tok_count = 0

        self._build_ui()
        self._apply_dark_scrollbars()

        if initial_checkpoint:
            self._ckpt_var.set(initial_checkpoint)
            self.after(200, self._load_model)

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        # Root PanedWindow: left | right
        paned = tk.PanedWindow(self, orient="horizontal",
                               bg=C["bg"], sashwidth=4, sashrelief="flat",
                               handlesize=0)
        paned.pack(fill="both", expand=True, padx=4, pady=4)

        left  = _frame(paned, bg=C["bg2"])
        right = _frame(paned, bg=C["bg"])
        paned.add(left,  minsize=280, width=310)
        paned.add(right, minsize=500)

        self._build_left(left)
        self._build_right(right)

    # ── Left panel ────────────────────────────────────────────────────────────

    def _build_left(self, parent):
        parent.columnconfigure(0, weight=1)

        row = 0

        # ── Section: Model ────────────────────────────────────────────────────
        self._section_label(parent, "MODEL", row); row += 1

        ckpt_frame = _frame(parent)
        ckpt_frame.grid(row=row, column=0, sticky="ew", padx=8, pady=2)
        ckpt_frame.columnconfigure(0, weight=1)
        row += 1

        self._ckpt_var = tk.StringVar()
        _entry(ckpt_frame, textvariable=self._ckpt_var, width=22
               ).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        _button(ckpt_frame, "Browse", self._browse_ckpt,
                width=7).grid(row=0, column=1)

        _button(parent, "Load Model", self._load_model,
                width=26).grid(row=row, column=0, pady=(4, 2), padx=8)
        row += 1

        self._info_var = tk.StringVar(value="No model loaded")
        tk.Label(parent, textvariable=self._info_var, font=FONT_SMALL,
                 bg=C["bg2"], fg=C["fg_dim"], wraplength=270,
                 justify="left").grid(row=row, column=0, sticky="w",
                                      padx=8, pady=2)
        row += 1
        self._sep(parent, row); row += 1

        # ── Section: Prompt ───────────────────────────────────────────────────
        self._section_label(parent, "PROMPT", row); row += 1

        self._prompt_txt = tk.Text(
            parent, height=6, font=FONT_MONO,
            bg=C["bg3"], fg=C["prompt"],
            insertbackground=C["fg"], relief="flat",
            wrap="word", undo=True,
            highlightthickness=1, highlightcolor=C["border"],
            highlightbackground=C["border"],
        )
        self._prompt_txt.grid(row=row, column=0, sticky="ew",
                              padx=8, pady=2)
        self._prompt_txt.insert("1.0", "Once upon a time")
        row += 1
        self._sep(parent, row); row += 1

        # ── Section: Parameters ───────────────────────────────────────────────
        self._section_label(parent, "PARAMETERS", row); row += 1

        self._max_tokens = tk.IntVar(value=200)
        self._temperature = tk.DoubleVar(value=0.8)
        self._top_k_var  = tk.IntVar(value=50)
        self._top_p_var  = tk.DoubleVar(value=0.9)

        for f, _ in [
            _scale(parent, self._max_tokens, 10, 500, resolution=10,
                   label="Max tokens"),
            _scale(parent, self._temperature, 0.1, 2.0, resolution=0.05,
                   label="Temperature"),
            _scale(parent, self._top_k_var, 0, 200, resolution=1,
                   label="Top-k  (0=off)"),
            _scale(parent, self._top_p_var, 0.0, 1.0, resolution=0.01,
                   label="Top-p"),
        ]:
            f.grid(row=row, column=0, sticky="ew", padx=8, pady=1)
            row += 1

        # Sampling mode
        mode_frame = _frame(parent)
        mode_frame.grid(row=row, column=0, sticky="w", padx=8, pady=2)
        row += 1
        _label(mode_frame, "Mode:", fg=C["fg_dim"]).pack(side="left")
        self._sampling_var = tk.BooleanVar(value=True)
        for text, val in [("Sample", True), ("Greedy", False)]:
            tk.Radiobutton(
                mode_frame, text=text, variable=self._sampling_var,
                value=val, bg=C["bg2"], fg=C["fg"],
                selectcolor=C["bg3"], activebackground=C["bg2"],
                font=FONT_SMALL,
            ).pack(side="left", padx=4)

        # Seed
        seed_frame = _frame(parent)
        seed_frame.grid(row=row, column=0, sticky="w", padx=8, pady=2)
        row += 1
        _label(seed_frame, "Seed:", fg=C["fg_dim"]).pack(side="left")
        self._seed_var = tk.StringVar(value="")
        _entry(seed_frame, textvariable=self._seed_var,
               width=8).pack(side="left", padx=4)
        _label(seed_frame, "(blank = random)", fg=C["fg_dim"],
               font=FONT_SMALL).pack(side="left")

        # Presets
        preset_frame = _frame(parent)
        preset_frame.grid(row=row, column=0, sticky="w", padx=8, pady=4)
        row += 1
        _label(preset_frame, "Preset:", fg=C["fg_dim"]).pack(side="left")
        self._preset_var = tk.StringVar(value="Balanced")
        preset_box = ttk.Combobox(
            preset_frame, textvariable=self._preset_var,
            values=list(PRESETS.keys()), state="readonly",
            width=14, font=FONT_SMALL,
        )
        preset_box.pack(side="left", padx=4)
        preset_box.bind("<<ComboboxSelected>>", self._apply_preset)

        self._sep(parent, row); row += 1

        # ── Generate / Stop buttons ───────────────────────────────────────────
        btn_frame = _frame(parent)
        btn_frame.grid(row=row, column=0, sticky="ew", padx=8, pady=6)
        btn_frame.columnconfigure(0, weight=1)
        btn_frame.columnconfigure(1, weight=1)

        self._gen_btn  = _button(btn_frame, "Generate",  self._start_generation,
                                 width=12)
        self._stop_btn = _button(btn_frame, "Stop",       self._stop_generation,
                                 bg=C["btn_stop"], width=8,
                                 state="disabled")
        self._gen_btn .grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self._stop_btn.grid(row=0, column=1, sticky="ew")

    # ── Right panel ───────────────────────────────────────────────────────────

    def _build_right(self, parent):
        parent.rowconfigure(0, weight=1)
        parent.columnconfigure(0, weight=1)

        # Output text area
        out_frame = _frame(parent, bg=C["bg"])
        out_frame.grid(row=0, column=0, sticky="nsew", padx=(4, 4), pady=(4, 0))
        out_frame.rowconfigure(0, weight=1)
        out_frame.columnconfigure(0, weight=1)

        self._output = tk.Text(
            out_frame, font=FONT_MONO,
            bg=C["bg"], fg=C["fg"],
            insertbackground=C["fg"],
            relief="flat", wrap="word",
            state="disabled",
            highlightthickness=1,
            highlightcolor=C["border"],
            highlightbackground=C["border"],
        )
        self._output.grid(row=0, column=0, sticky="nsew")
        self._output.tag_configure("prompt",    foreground=C["prompt"])
        self._output.tag_configure("generated", foreground=C["generated"])
        self._output.tag_configure("error",     foreground=C["error"])
        self._output.tag_configure("info",      foreground=C["fg_dim"])

        vsb = tk.Scrollbar(out_frame, orient="vertical",
                           command=self._output.yview,
                           bg=C["bg3"], troughcolor=C["bg3"])
        vsb.grid(row=0, column=1, sticky="ns")
        self._output.configure(yscrollcommand=vsb.set)

        # Stats bar
        stats_frame = _frame(parent, bg=C["bg3"])
        stats_frame.grid(row=1, column=0, sticky="ew", padx=4, pady=(2, 2))

        self._stats_var = tk.StringVar(value="Ready")
        tk.Label(stats_frame, textvariable=self._stats_var,
                 bg=C["bg3"], fg=C["fg_dim"],
                 font=FONT_SMALL, anchor="w",
                 ).pack(side="left", padx=8, pady=3)

        # Action buttons row
        act_frame = _frame(parent, bg=C["bg"])
        act_frame.grid(row=2, column=0, sticky="ew", padx=4, pady=(0, 4))

        _button(act_frame, "Clear Output", self._clear_output,
                bg=C["btn_clear"], width=14
                ).pack(side="right", padx=4)
        _button(act_frame, "Copy Output", self._copy_output,
                bg=C["btn_clear"], width=14
                ).pack(side="right")

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _section_label(self, parent, text, row):
        tk.Label(parent, text=text, font=FONT_TITLE,
                 bg=C["bg2"], fg=C["fg_dim"], anchor="w",
                 ).grid(row=row, column=0, sticky="ew", padx=8, pady=(8, 2))

    def _sep(self, parent, row):
        ttk.Separator(parent, orient="horizontal"
                      ).grid(row=row, column=0, sticky="ew",
                             padx=8, pady=4)

    def _apply_dark_scrollbars(self):
        self.option_add("*Scrollbar.background",   C["bg3"])
        self.option_add("*Scrollbar.troughColor",  C["bg"])
        self.option_add("*Scrollbar.relief",       "flat")

    def _write_output(self, text: str, tag: str = "generated"):
        self._output.configure(state="normal")
        self._output.insert("end", text, tag)
        self._output.see("end")
        self._output.configure(state="disabled")

    def _clear_output(self):
        self._output.configure(state="normal")
        self._output.delete("1.0", "end")
        self._output.configure(state="disabled")
        self._stats_var.set("Ready")

    def _copy_output(self):
        text = self._output.get("1.0", "end-1c")
        self.clipboard_clear()
        self.clipboard_append(text)
        self._stats_var.set("Copied to clipboard.")

    # ── Model loading ─────────────────────────────────────────────────────────

    def _browse_ckpt(self):
        path = filedialog.askopenfilename(
            title="Select checkpoint",
            filetypes=[("PyTorch checkpoint", "*.pt *.pth"), ("All files", "*.*")],
            initialdir=str(Path(__file__).parent.parent / "models" / "checkpoints"),
        )
        if path:
            self._ckpt_var.set(path)

    def _load_model(self):
        path = self._ckpt_var.get().strip()
        if not path:
            messagebox.showwarning("No checkpoint", "Please select a checkpoint file.")
            return
        self._info_var.set("Loading…")
        self.update_idletasks()
        try:
            info = self._engine.load(path)
        except Exception as exc:
            self._info_var.set(f"Error: {exc}")
            messagebox.showerror("Load error", str(exc))
            return

        lines = [
            f"{info['n_params']} params  |  {info['device']}",
            f"Layers {info['n_layers']}  d_model {info['d_model']}  heads {info['n_heads']}",
            f"seq_len {info['seq_len']}  val_loss {info['val_loss']}  step {info['step']}",
        ]
        self._info_var.set("\n".join(lines))
        self._write_output(
            f"[Model loaded: {Path(path).name}  {info['n_params']} params]\n",
            tag="info",
        )

    # ── Preset ────────────────────────────────────────────────────────────────

    def _apply_preset(self, _event=None):
        name = self._preset_var.get()
        p = PRESETS.get(name, {})
        if "temperature"  in p: self._temperature .set(p["temperature"])
        if "top_k"        in p: self._top_k_var   .set(p["top_k"])
        if "top_p"        in p: self._top_p_var   .set(p["top_p"])
        if "use_sampling" in p: self._sampling_var.set(p["use_sampling"])

    # ── Generation ────────────────────────────────────────────────────────────

    def _start_generation(self):
        if not self._engine.is_loaded:
            messagebox.showwarning("No model", "Load a model checkpoint first.")
            return
        if self._gen_thread and self._gen_thread.is_alive():
            return

        prompt = self._prompt_txt.get("1.0", "end-1c").strip()
        if not prompt:
            messagebox.showwarning("Empty prompt", "Please enter a prompt.")
            return

        seed_str = self._seed_var.get().strip()
        seed = int(seed_str) if seed_str.isdigit() else None

        params = dict(
            max_new_tokens = self._max_tokens.get(),
            temperature    = self._temperature.get(),
            top_k          = self._top_k_var.get(),
            top_p          = self._top_p_var.get(),
            use_sampling   = self._sampling_var.get(),
            seed           = seed,
            stop_event     = self._stop_evt,
        )

        # Display prompt in output
        self._write_output(prompt, tag="prompt")
        self._write_output(" ", tag="generated")

        self._stop_evt.clear()
        self._gen_btn .configure(state="disabled")
        self._stop_btn.configure(state="normal")
        self._t_start   = time.perf_counter()
        self._tok_count = 0
        self._stats_var.set("Generating…")

        def _worker():
            try:
                for tok, is_last in self._engine.generate_stream(prompt, **params):
                    self._token_q.put((tok, is_last))
            except Exception as exc:
                self._token_q.put((f"\n[ERROR: {exc}]", True))
            finally:
                self._token_q.put(None)  # sentinel

        self._gen_thread = threading.Thread(target=_worker, daemon=True)
        self._gen_thread.start()
        self.after(50, self._poll_queue)

    def _poll_queue(self):
        """Drain the token queue and update UI; re-schedule until done."""
        try:
            while True:
                item = self._token_q.get_nowait()
                if item is None:
                    # Generation finished
                    self._on_generation_done()
                    return
                tok, is_last = item
                tag = "error" if tok.startswith("\n[ERROR") else "generated"
                self._write_output(tok, tag=tag)
                self._tok_count += 1
                elapsed = time.perf_counter() - self._t_start
                speed   = self._tok_count / elapsed if elapsed > 0 else 0
                self._stats_var.set(
                    f"Tokens: {self._tok_count}  |  "
                    f"Speed: {speed:.1f} tok/s  |  "
                    f"Elapsed: {elapsed:.1f}s"
                )
        except queue.Empty:
            pass
        self.after(50, self._poll_queue)

    def _on_generation_done(self):
        self._write_output("\n", tag="generated")
        elapsed = time.perf_counter() - self._t_start
        speed   = self._tok_count / elapsed if elapsed > 0 else 0
        self._stats_var.set(
            f"Done  |  {self._tok_count} tokens  |  "
            f"{speed:.1f} tok/s  |  {elapsed:.1f}s"
        )
        self._gen_btn .configure(state="normal")
        self._stop_btn.configure(state="disabled")

    def _stop_generation(self):
        self._stop_evt.set()
        self._stats_var.set("Stopping…")

    # ── Window close ─────────────────────────────────────────────────────────

    def _on_close(self):
        self._stop_evt.set()
        self.destroy()


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="GPT Text Generator GUI")
    ap.add_argument("--checkpoint", "-c", default="",
                    help="Path to a .pt checkpoint to load on startup")
    args = ap.parse_args()

    # Default to latest.pt if it exists and no path given
    if not args.checkpoint:
        default = Path(__file__).parent.parent / "models" / "checkpoints" / "latest.pt"
        if default.exists():
            args.checkpoint = str(default)

    app = GeneratorApp(initial_checkpoint=args.checkpoint)
    app.mainloop()


if __name__ == "__main__":
    main()
