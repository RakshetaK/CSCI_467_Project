"""Collect handwritten digits with a Wacom tablet, following Alpaydin et al.

Protocol (from the pendigits documentation and the paper):
  * each writer writes 250 digits (25 of each) in random order;
  * each screen shows five boxes with the digit to write above each box;
  * a box is 500 x 500 tablet units; writers write only inside the boxes;
  * a "Clear" button under each box erases it if the writer is unhappy;
  * the first ten digits are practice and are dropped from the dataset,
    but nothing on screen tells the writer this.

Only the pen trajectory is recorded: every pen-down/move/up event, as
(x, y, t_ms) with x, y in 0..500 box units (y up, origin bottom-left, like
pendigits-orig). The optical image is generated from the same trajectory
later by export.py, exactly as the paper does for its static representation.

Usage:
    python3 collect.py --writer 1
Progress is saved after every screen; re-running with the same writer resumes.
"""
import argparse
import json
import os
import random
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

from features import TABLET_RES

HERE = Path(__file__).resolve().parent
BOXES_PER_SCREEN = 5
INK = "#111111"


def make_prompts(rng, per_digit, warmup):
    practice = [{"label": d, "warmup": True} for d in rng.sample(range(10), 10)][:warmup]
    while len(practice) < warmup:   # more than ten practice digits requested
        practice.append({"label": rng.randrange(10), "warmup": True})
    main = [{"label": d, "warmup": False} for d in range(10) for _ in range(per_digit)]
    rng.shuffle(main)
    return practice + main


def load_or_create(path, writer, per_digit, warmup, seed):
    if path.exists():
        with open(path) as f:
            return json.load(f)
    seed = seed if seed is not None else random.randrange(2**31)
    return {
        "writer": writer,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": seed,
        "tablet_resolution": TABLET_RES,
        "coordinates": "x right, y up, origin at bottom-left of the box",
        "prompts": make_prompts(random.Random(seed), per_digit, warmup),
        "samples": [],
    }


def save(session, path):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(session, f)
    os.replace(tmp, path)   # never leave a half-written file behind


class Box:
    """One writing box: prompt digit, canvas, Clear button."""

    def __init__(self, parent, size, column):
        self.size = size
        self.prompt = tk.Label(parent, font=("Helvetica", 40, "bold"))
        self.prompt.grid(row=0, column=column, pady=(0, 6))
        frame = tk.Frame(parent, bd=2, relief="solid", bg="black")
        frame.grid(row=1, column=column, padx=12)
        self.canvas = tk.Canvas(frame, width=size, height=size, bg="white",
                                highlightthickness=0, bd=0, cursor="crosshair")
        self.canvas.pack()
        tk.Button(parent, text="Clear", font=("Helvetica", 16), width=8,
                  command=self.clear).grid(row=2, column=column, pady=8)
        self.canvas.bind("<ButtonPress-1>", self.pen_down)
        self.canvas.bind("<B1-Motion>", self.pen_move)
        self.canvas.bind("<ButtonRelease-1>", self.pen_up)
        self.on_change = lambda: None
        self.reset(None)

    def reset(self, label):
        self.label = label
        self.prompt.config(text="" if label is None else str(label))
        self.strokes, self.clears, self.t0, self.last_xy = [], 0, None, None
        self.canvas.delete("all")

    def clear(self):
        self.canvas.delete("all")
        self.strokes, self.t0, self.last_xy = [], None, None
        self.clears += 1
        self.on_change()

    def to_tablet(self, cx, cy):
        # Clamp: writers write inside the box; a stroke that wanders out is
        # pinned to the edge (Tk keeps sending it to this canvas).
        cx = min(max(cx, 0), self.size)
        cy = min(max(cy, 0), self.size)
        return (round(cx / self.size * TABLET_RES),
                round((self.size - cy) / self.size * TABLET_RES))

    def add_point(self, event):
        x, y = self.to_tablet(event.x, event.y)
        if self.t0 is None:
            self.t0 = event.time
        stroke = self.strokes[-1]
        if stroke and stroke[-1][:2] == [x, y]:
            return
        stroke.append([x, y, (event.time - self.t0) & 0xFFFFFFFF])
        cx = min(max(event.x, 0), self.size)
        cy = min(max(event.y, 0), self.size)
        if self.last_xy:
            self.canvas.create_line(*self.last_xy, cx, cy, fill=INK, width=3,
                                    capstyle="round", smooth=False)
        else:
            self.canvas.create_oval(cx - 1.5, cy - 1.5, cx + 1.5, cy + 1.5, fill=INK, outline=INK)
        self.last_xy = (cx, cy)

    def pen_down(self, event):
        if self.label is None:   # unused box on the last screen
            return
        self.strokes.append([])
        self.last_xy = None
        self.add_point(event)
        self.on_change()

    def pen_move(self, event):
        if self.strokes:
            self.add_point(event)

    def pen_up(self, event):
        if self.strokes:
            self.add_point(event)
        self.last_xy = None
        self.on_change()

    @property
    def has_ink(self):
        return any(self.strokes)


class Collector:
    def __init__(self, root, session, path, box_px):
        self.root, self.session, self.path = root, session, path
        prompts = session["prompts"]
        self.screens = [list(range(i, min(i + BOXES_PER_SCREEN, len(prompts))))
                        for i in range(0, len(prompts), BOXES_PER_SCREEN)]
        self.screen = len(session["samples"]) // BOXES_PER_SCREEN

        root.title(f"Digit collection: writer {session['writer']}")
        root.configure(padx=20, pady=20)
        self.header = tk.Label(root, font=("Helvetica", 18))
        self.header.pack(pady=(0, 4))
        tk.Label(root, font=("Helvetica", 14), fg="#555",
                 text="Write the digit shown above each box, inside the box. "
                      "Press Clear to redo a box.").pack(pady=(0, 16))
        grid = tk.Frame(root)
        grid.pack()
        self.boxes = [Box(grid, box_px, c) for c in range(BOXES_PER_SCREEN)]
        for b in self.boxes:
            b.on_change = self.update_next
        bottom = tk.Frame(root)
        bottom.pack(fill="x", pady=(16, 0))
        self.next_btn = tk.Button(bottom, text="Next screen  ▶", font=("Helvetica", 18),
                                  command=self.next_screen)
        self.next_btn.pack(side="right")
        tk.Button(bottom, text="Save & quit", font=("Helvetica", 14),
                  command=self.quit).pack(side="left")
        root.bind("<Return>", lambda e: self.next_screen())
        root.protocol("WM_DELETE_WINDOW", self.quit)
        self.show_screen()

    def show_screen(self):
        if self.screen >= len(self.screens):
            return self.finish()
        idx = self.screens[self.screen]
        for b, i in zip(self.boxes, idx + [None] * BOXES_PER_SCREEN):
            b.reset(None if i is None else self.session["prompts"][i]["label"])
            b.canvas.config(state="normal" if i is not None else "disabled",
                            bg="white" if i is not None else "#ddd")
        self.header.config(text=f"Screen {self.screen + 1} of {len(self.screens)}")
        self.update_next()

    def active_boxes(self):
        return [b for b in self.boxes if b.label is not None]

    def update_next(self):
        ok = all(b.has_ink for b in self.active_boxes())
        self.next_btn.config(state="normal" if ok else "disabled")

    def next_screen(self):
        if self.screen >= len(self.screens) or not all(b.has_ink for b in self.active_boxes()):
            return
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        for pos, (b, i) in enumerate(zip(self.boxes, self.screens[self.screen])):
            p = self.session["prompts"][i]
            self.session["samples"].append({
                "index": i, "label": p["label"], "warmup": p["warmup"],
                "screen": self.screen, "box": pos, "clears": b.clears,
                "written_at": now, "strokes": [s for s in b.strokes if s],
            })
        save(self.session, self.path)
        self.screen += 1
        self.show_screen()

    def finish(self):
        save(self.session, self.path)
        for b in self.boxes:
            b.reset(None)
        self.next_btn.config(state="disabled")
        self.header.config(text="Done. Thank you!")
        messagebox.showinfo("Finished", f"All digits collected.\nSaved to {self.path}")

    def quit(self):
        unsaved = any(b.has_ink for b in self.boxes) and self.screen < len(self.screens)
        if unsaved and not messagebox.askyesno(
                "Quit", "The digits on this screen are not saved yet and will be "
                        "asked again next time. Quit anyway?"):
            return
        save(self.session, self.path)
        self.root.destroy()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--writer", type=int, required=True, help="writer ID (integer)")
    ap.add_argument("--out", type=Path, default=HERE / "data" / "raw", help="where session files go")
    ap.add_argument("--per-digit", type=int, default=25, help="digits of each class (paper: 25 -> 250 total)")
    ap.add_argument("--warmup", type=int, default=10, help="practice digits dropped later (paper: 10)")
    ap.add_argument("--box", type=int, default=0, help="box size in screen pixels (default: fit screen)")
    ap.add_argument("--seed", type=int, default=None, help="random seed for the prompt order")
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"writer_{args.writer:03d}.json"
    session = load_or_create(path, args.writer, args.per_digit, args.warmup, args.seed)
    if path.exists():
        print(f"Resuming {path}: {len(session['samples'])}/{len(session['prompts'])} digits done")
    save(session, path)

    root = tk.Tk()
    box = args.box or max(150, min(300, (root.winfo_screenwidth() - 200) // BOXES_PER_SCREEN - 28))
    Collector(root, session, path, box)
    root.mainloop()


if __name__ == "__main__":
    main()
