"""Practice pad: write digits with a trackpad, mouse or Wacom pen and see both
representations and a prediction for each. Nothing is saved.

After every stroke it shows:
  * pen-based: the 8 resampled points (the 16 pendigits features), in order;
  * optical:   the 32x32 bitmap drawn from your trajectory and its 8x8 features;
  * a 3-nearest-neighbour prediction from each representation, using the UCI
    training sets (pendigits.tra / optdigits.tra) as the reference.

    python3 pad.py
Trackpad: hold the click down while you draw (or turn on three-finger drag).
Keys: c or Escape clears the box.
"""
import tkinter as tk

import numpy as np

import features as F
from collect import Box
from verify import OPT, PEN, csv

PANEL = 192   # side of each preview panel, in screen pixels
K = 3


class KNN:
    def __init__(self, path):
        self.X, self.y = csv(path)
        self.X = self.X.astype(float)
        self.sq = (self.X ** 2).sum(1)

    def predict(self, x):
        d = self.sq - 2 * self.X @ x   # + |x|^2, same for every row
        votes = self.y[np.argsort(d)[:K]]
        return np.bincount(votes, minlength=10).argmax(), votes


class Pad:
    def __init__(self, root):
        self.pen_knn = KNN(PEN / "pendigits.tra")
        self.opt_knn = KNN(OPT / "optdigits.tra")

        root.title("Digit practice pad")
        root.configure(padx=20, pady=20)
        root.bind("<Escape>", lambda e: self.box.clear())
        root.bind("c", lambda e: self.box.clear())

        left = tk.Frame(root)
        left.grid(row=0, column=0, sticky="n", padx=(0, 24))
        self.box = Box(left, 320, 0)
        self.box.reset("Write a digit")
        self.box.prompt.config(font=("Helvetica", 22))
        self.box.on_change = self.update

        right = tk.Frame(root)
        right.grid(row=0, column=1, sticky="n")
        self.pen_cv = self.panel(right, 0, "Pen-based: 8 resampled points")
        self.bmp_cv = self.panel(right, 1, "Optical: 32×32 bitmap")
        self.blk_cv = self.panel(right, 2, "Optical: 8×8 features (0–16)")
        self.pen_txt = tk.Label(right, font=("Menlo", 11), justify="left", anchor="w")
        self.pen_txt.grid(row=2, column=0, columnspan=3, sticky="w", pady=(8, 0))
        self.pred = tk.Label(right, font=("Helvetica", 20), justify="left", anchor="w")
        self.pred.grid(row=3, column=0, columnspan=3, sticky="w", pady=(16, 0))
        tk.Label(right, fg="#666", font=("Helvetica", 12), anchor="w", justify="left",
                 text=f"{K}-nearest neighbours against the UCI training sets "
                      f"({len(self.pen_knn.y)} pen digits, {len(self.opt_knn.y)} optical digits).\n"
                      "Votes are the labels of the closest training digits."
                 ).grid(row=4, column=0, columnspan=3, sticky="w", pady=(6, 0))
        self.update()

    def panel(self, parent, col, title):
        tk.Label(parent, text=title, font=("Helvetica", 13)).grid(row=0, column=col, padx=8)
        cv = tk.Canvas(parent, width=PANEL, height=PANEL, bg="white",
                       highlightthickness=1, highlightbackground="#999")
        cv.grid(row=1, column=col, padx=8)
        return cv

    def update(self):
        for cv in (self.pen_cv, self.bmp_cv, self.blk_cv):
            cv.delete("all")
        strokes = [[p[:2] for p in s] for s in self.box.strokes if s]
        if not strokes:
            self.pen_txt.config(text="")
            self.pred.config(text="Pen: –     Optical: –")
            return
        pen = F.pen_features(strokes)
        bitmap, blocks = F.optical_features(strokes)
        self.draw_pen(pen)
        self.draw_grid(self.bmp_cv, bitmap, 1)
        self.draw_grid(self.blk_cv, blocks.reshape(8, 8), 16, numbers=True)
        self.pen_txt.config(text="pen features: " + " ".join(f"{v:3d}" for v in pen))
        p, pv = self.pen_knn.predict(pen.astype(float))
        o, ov = self.opt_knn.predict(blocks.astype(float))
        self.pred.config(text=f"Pen: {p}  (votes {pv.tolist()})      "
                              f"Optical: {o}  (votes {ov.tolist()})")

    def draw_pen(self, pen):
        m = 16
        s = PANEL - 2 * m
        pts = [(m + x / 100 * s, m + (1 - y / 100) * s) for x, y in pen.reshape(-1, 2)]
        self.pen_cv.create_line(*[c for p in pts for c in p], fill="#bbb", width=2)
        for i, (x, y) in enumerate(pts, 1):
            self.pen_cv.create_oval(x - 9, y - 9, x + 9, y + 9, fill="#1f6feb", outline="")
            self.pen_cv.create_text(x, y, text=str(i), fill="white", font=("Helvetica", 10, "bold"))

    def draw_grid(self, cv, a, vmax, numbers=False):
        n = a.shape[0]
        c = PANEL / n
        for r in range(n):
            for k in range(n):
                v = a[r, k] / vmax
                if v == 0 and not numbers:
                    continue
                g = int(255 * (1 - v))
                cv.create_rectangle(k * c, r * c, (k + 1) * c, (r + 1) * c,
                                    fill=f"#{g:02x}{g:02x}{g:02x}", outline="#eee" if numbers else "")
                if numbers:
                    cv.create_text(k * c + c / 2, r * c + c / 2, text=str(a[r, k]),
                                   fill="white" if v > 0.5 else "#333", font=("Helvetica", 9))


def main():
    root = tk.Tk()
    Pad(root)
    root.mainloop()


if __name__ == "__main__":
    main()
