#!/usr/bin/env python3
"""
cc_paint.py -- Balken-Maske von Hand malen (nur 0 Grad), Rest automatisch.

Du malst und loeschst Voxel direkt in der FA-Karte der ersten Rotation (Fenster mit drei Schnittansichten). Beim Beenden (Taste q oder Fenster
schliessen) wird die Maske gespeichert und mit einer bildbasierten starren Registrierung (nur FA, Drehung um --axis plus Verschiebung; Drehsinn
wird aus den nominalen Winkeln und dem besseren Bildvergleich bestimmt) auf die anderen Rotationen uebertragen. V1 wird NIE gelesen
(die Datei v1.nii.gz wird nicht geoeffnet); als Unterlage gibt es nur Skalare (FA, b0, MD, CL).

Bedienung im Fenster (die Ansichten sind Schnitte im Voxelraster der Aufnahme; die aktive Ansicht ist die, in der zuletzt die Maus war)
  linke Maustaste ziehen  : malen            rechte Maustaste ziehen : loeschen       mittlere Maustaste : Fadenkreuz dorthin setzen
  Mausrad                 : Schicht wechseln (mit Strg: 5 Schichten)                  Pfeil hoch/runter  : Schicht +-1 (mit Umschalt 5)
  + / -                   : Pinselradius      b : Pinsel 2D (nur diese Schicht) / 3D (Kugel)
  f                       : FA-Filter an/aus (malt nur Voxel mit FA >= Schwelle; Loeschen ist nie gefiltert)     , / .  : Schwelle -/+ 0.025
  d                       : MD-Filter an/aus (malt nur Voxel mit MD <= Grenze; schliesst Fluessigkeit/Ventrikelraender aus)   k / l : Grenze -/+ 10 %
  m                       : Unterlage wechseln (FA, b0, MD, CL)   [ / ]  : Kontrast      z : Zoom um das Fadenkreuz an/aus
  u (oder Strg+z)         : rueckgaengig      i : Schichten zwischen gezeichneten Schichten der aktiven Ansicht auffuellen (Formen-Interpolation)
  x                       : aktuelle Schicht der aktiven Ansicht leeren               s : speichern            q : speichern und beenden

Gemalt wird nur innerhalb der Hirnmaske. Tipp: Mit FA-Filter und 3D-Pinsel (Radius 2-3) genuegt es, den Balken in einigen Ansichten zu uebermalen;
Ueberstehendes mit der rechten Taste wegnehmen. Die Maske hat das Gitter der FA-Karte (gleiches Gitter wie V1), kann also direkt auf V1 angewendet werden.
"""
import argparse
import json
import os
import re
import sys
import textwrap

import numpy as np
import nibabel as nib
from nibabel.affines import apply_affine
from scipy import ndimage as ndi
from scipy.optimize import minimize

VIEW_AXES = {0: (1, 2), 1: (0, 2), 2: (0, 1)}      # Ansicht v: feste Achse v, waagerecht/senkrecht = diese Achsen


# ---------------------------------------------------------------- Registrierung (nur FA)
def rodrigues(axis, ang_deg):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a); t = np.radians(ang_deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * (K @ K)


def wrap(d):
    return (np.asarray(d, float) + 90.0) % 180.0 - 90.0


class Acq:
    """Nur FA und Gehirnmaske."""
    def __init__(self, d):
        m = os.path.join(d, "maps")
        img = nib.load(os.path.join(m, "fa.nii.gz"))
        self.aff, self.inv, self.header = img.affine, np.linalg.inv(img.affine), img.header
        self.fa = np.nan_to_num(img.get_fdata())
        self.mask = nib.load(os.path.join(m, "brain_mask.nii.gz")).get_fdata() > 0.5
        vox = np.sqrt((self.aff[:3, :3] ** 2).sum(0)).mean()
        self.fas = ndi.gaussian_filter(self.fa * self.mask, 1.5 * 1.8 / vox).astype(np.float32)
        self.ms = ndi.gaussian_filter(self.mask.astype(np.float32), 1.0)
        self.idx = np.argwhere(self.mask)
        self.com = apply_affine(self.aff, self.idx).mean(0)

    def sample(self, arr, W, order=1):
        return ndi.map_coordinates(arr, apply_affine(self.inv, W).T, order=order, mode="constant", cval=0.0)


def register(a0, a1, axis, alpha0, npts=6000, seed=0):
    rng = np.random.default_rng(seed)
    sel = a1.idx[rng.choice(len(a1.idx), min(npts, len(a1.idx)), replace=False)]
    W1 = apply_affine(a1.aff, sel); f1 = a1.fas[tuple(sel.T)]
    c0 = a0.com; t0 = a1.com - a0.com

    def ncc(x):
        R = rodrigues(axis, x[0]); t = x[1:4]
        W0 = (R.T @ (W1 - c0 - t).T).T + c0
        f0 = a0.sample(a0.fas, W0); m0 = a0.sample(a0.ms, W0)
        ok = m0 > 0.5
        if ok.mean() < 0.5 or f0[ok].std() < 1e-6:
            return 1.0
        return -float(np.corrcoef(f0[ok], f1[ok])[0, 1])

    x0 = np.array([alpha0, *t0])
    simplex = np.vstack([x0] + [x0 + np.eye(4)[i] * st for i, st in enumerate([3.0, 4.0, 4.0, 4.0])])
    r = minimize(ncc, x0, method="Nelder-Mead", options=dict(initial_simplex=simplex, xatol=1e-2, fatol=1e-6, maxiter=400))
    return float(r.x[0]), np.array(r.x[1:4]), float(-r.fun)


def find_rotation(a0, a1, axis, phi):
    """Drehsinn unbekannt: beide Vorzeichen des nominalen Winkels probieren, den besseren Bildvergleich nehmen."""
    cands = [phi] if abs(wrap(2 * phi)) < 5 else [phi, -phi]
    res = [register(a0, a1, axis, c) + (c,) for c in cands]
    best = max(res, key=lambda x: x[2])
    return best, res


# ---------------------------------------------------------------- Pinsel
def disc_offsets(r):
    n = int(np.ceil(r)); g = np.arange(-n, n + 1)
    A, B = np.meshgrid(g, g, indexing="ij"); m = A ** 2 + B ** 2 <= r * r + 1e-9
    return np.stack([A[m], B[m]], 1)


def sphere_offsets(r):
    n = int(np.ceil(r)); g = np.arange(-n, n + 1)
    A, B, C = np.meshgrid(g, g, g, indexing="ij"); m = A ** 2 + B ** 2 + C ** 2 <= r * r + 1e-9
    return np.stack([A[m], B[m], C[m]], 1)


def interpolate_axis(mask, brain, axis, max_gap=8):
    """Formen-Interpolation zwischen belegten Schichten entlang 'axis'. Gibt die NEUEN Voxel (bool-Volumen) zurueck."""
    vm = np.moveaxis(mask, axis, 0)
    drawn = np.where(vm.reshape(vm.shape[0], -1).any(axis=1))[0]
    new = np.zeros_like(vm)
    gaps = []
    for s1, s2 in zip(drawn[:-1], drawn[1:]):
        if s2 - s1 <= 1:
            continue
        if s2 - s1 > max_gap:
            gaps.append((int(s1), int(s2))); continue
        sd = lambda m2: ndi.distance_transform_edt(m2) - ndi.distance_transform_edt(~m2)
        d1, d2 = sd(vm[s1]), sd(vm[s2])
        for s in range(s1 + 1, s2):
            al = (s - s1) / float(s2 - s1)
            new[s] = ((1 - al) * d1 + al * d2) > 0
    new = np.moveaxis(new, 0, axis) & brain & ~mask
    return new, len(drawn), gaps


class Painter:
    def __init__(self, maps, brain, mask0, aff, header, a, out_path):
        import matplotlib.pyplot as plt
        self.plt = plt
        self.maps, self.names = maps, list(maps)
        self.under = 0
        self.vmax = {n: v for n, v in {"FA": 0.8}.items()}
        for n in self.names:
            if n not in self.vmax:
                arr = maps[n][brain]
                self.vmax[n] = float(np.percentile(arr, 99)) if arr.size else 1.0
        self.fa = maps["FA"]
        self.brain, self.mask = brain, (mask0 & brain).copy()
        self.mflat = self.mask.reshape(-1)
        self.shape = self.mask.shape
        self.aff, self.header, self.out_path = aff, header, out_path
        ii = np.argwhere(brain)
        self.cur = np.rint(ii.mean(0)).astype(int) if len(ii) else np.array([s // 2 for s in self.shape])
        if mask0.any():
            self.cur = np.rint(np.argwhere(self.mask).mean(0)).astype(int)
        self.active = 2
        self.r, self.mode3d, self.filter, self.thr = 2.0, True, True, a.fa_filter
        self.md = maps.get("MD")                                  # in 1e-3 mm^2/s
        self.md_filter, self.md_max = False, None
        if self.md is not None:
            ref = self.md[brain & (self.fa >= 0.4)]
            base = float(np.median(ref)) if ref.size > 50 else float(np.median(self.md[brain]))
            self.md_max = float(getattr(a, "md_max", None) or getattr(a, "md_mult", 2.0) * base)
            self.md_filter = True
            print("MD-Filter: Grenze %.3f x1e-3 mm2/s (Median der weissen Substanz mit FA >= 0.4: %.3f); aendern: Tasten k/l, ausschalten: d" % (self.md_max, base))
        self.zoom = False
        self.undo_stack, self.stroke, self.painting = [], None, None
        self.vs = np.sqrt((aff[:3, :3] ** 2).sum(0))
        self.msg = "Bereit."
        self.saved_count = int(self.mask.sum())
        self.build()

    # ---- Aufbau
    def build(self):
        plt = self.plt
        for k in ("keymap.save", "keymap.quit", "keymap.fullscreen", "keymap.home", "keymap.back", "keymap.forward", "keymap.pan", "keymap.zoom",
                  "keymap.grid", "keymap.grid_minor", "keymap.yscale", "keymap.xscale", "keymap.copy", "keymap.help", "keymap.quit_all"):
            if k in plt.rcParams:
                plt.rcParams[k] = []
        plt.rcParams["toolbar"] = "None"
        self.fig = plt.figure(figsize=(14, 9.2))
        gs = self.fig.add_gridspec(2, 2, left=0.03, right=0.99, bottom=0.04, top=0.96, wspace=0.08, hspace=0.12)
        self.axs = [self.fig.add_subplot(gs[0, 0]), self.fig.add_subplot(gs[0, 1]), self.fig.add_subplot(gs[1, 0])]
        self.ax_info = self.fig.add_subplot(gs[1, 1]); self.ax_info.axis("off")
        self.im, self.ov, self.vl, self.hl = [], [], [], []
        for v, ax in enumerate(self.axs):
            aa, bb = VIEW_AXES[v]
            asp = self.vs[bb] / self.vs[aa]
            blank = np.zeros((self.shape[bb], self.shape[aa]))
            self.im.append(ax.imshow(blank, origin="lower", cmap="gray", vmin=0, vmax=1, aspect=asp, interpolation="nearest"))
            self.ov.append(ax.imshow(np.zeros((self.shape[bb], self.shape[aa], 4)), origin="lower", aspect=asp, interpolation="nearest"))
            self.vl.append(ax.axvline(0, color="c", lw=0.6)); self.hl.append(ax.axhline(0, color="c", lw=0.6))
            ax.set_xlim(-0.5, self.shape[aa] - 0.5); ax.set_ylim(-0.5, self.shape[bb] - 0.5)
            ax.tick_params(labelsize=7)
        self.txt = self.ax_info.text(0.0, 1.0, "", va="top", ha="left", fontsize=8.5, family="monospace", transform=self.ax_info.transAxes)
        c = self.fig.canvas
        c.mpl_connect("button_press_event", self.on_press)
        c.mpl_connect("button_release_event", self.on_release)
        c.mpl_connect("motion_notify_event", self.on_motion)
        c.mpl_connect("scroll_event", self.on_scroll)
        c.mpl_connect("key_press_event", self.on_key)
        self.refresh()

    # ---- Anzeige
    def slice_of(self, arr, v):
        i, j, k = self.cur
        return arr[i, :, :] if v == 0 else (arr[:, j, :] if v == 1 else arr[:, :, k])

    def refresh(self, draw=True):
        name = self.names[self.under]
        for v in range(3):
            aa, bb = VIEW_AXES[v]
            self.im[v].set_data(self.slice_of(self.maps[name], v).T)
            self.im[v].set_clim(0, self.vmax[name])
            m = self.slice_of(self.mask, v).T
            rgba = np.zeros(m.shape + (4,)); rgba[..., 0] = 1.0; rgba[..., 1] = 0.1; rgba[..., 3] = 0.45 * m
            self.ov[v].set_data(rgba)
            self.vl[v].set_xdata([self.cur[aa], self.cur[aa]]); self.hl[v].set_ydata([self.cur[bb], self.cur[bb]])
            self.axs[v].set_title("%sAnsicht %d: Schicht %s = %d  (Achsen %s, %s)   Maske in dieser Schicht: %d Voxel"
                                  % (">> " if v == self.active else "", v + 1, "ijk"[v], self.cur[v], "ijk"[aa], "ijk"[bb], int(m.sum())),
                                  fontsize=8.5, color="r" if v == self.active else "k")
            if self.zoom:
                half = 28
                self.axs[v].set_xlim(self.cur[aa] - half, self.cur[aa] + half); self.axs[v].set_ylim(self.cur[bb] - half, self.cur[bb] + half)
            else:
                self.axs[v].set_xlim(-0.5, self.shape[aa] - 0.5); self.axs[v].set_ylim(-0.5, self.shape[bb] - 0.5)
        n = int(self.mask.sum())
        self.txt.set_text(
            "Maske: %d Voxel (%.0f mm3)\n"
            "Unterlage: %s | Kontrast bis %.2f\n"
            "Pinsel: r=%.1f, %s\n"
            "FA-Filter: %s (Schwelle %.3f)\n"
            "MD-Filter: %s\n"
            "Zoom: %s\n"
            "Fadenkreuz i,j,k = %d, %d, %d\n"
            "FA dort: %.2f | in Hirnmaske: %s\n\n"
            "%s\n\n"
            "linke Taste: malen\n"
            "rechte Taste: loeschen\n"
            "mittlere Taste: Fadenkreuz setzen\n"
            "Mausrad / Pfeil hoch-runter: Schicht\n"
            "   (Strg / Umschalt: 5 Schichten)\n"
            "+ -   Pinselradius      b  2D/3D-Pinsel\n"
            "f  FA-Filter an/aus     , .  Schwelle\n"
            "d  MD-Filter an/aus     k l  MD-Grenze\n"
            "m  Unterlage            [ ]  Kontrast\n"
            "z  Zoom\n"
            "u  rueckgaengig\n"
            "i  Zwischenschichten auffuellen\n"
            "   (entlang der aktiven Ansicht)\n"
            "x  aktuelle Schicht leeren\n"
            "s  speichern\n"
            "q  speichern, beenden, auf die\n"
            "   anderen Rotationen uebertragen\n\n"
            "Datei:\n%s"
            % (n, n * abs(np.linalg.det(self.aff[:3, :3])), name, self.vmax[name], self.r, "3D-Kugel" if self.mode3d else "2D-Scheibe",
               "an" if self.filter else "aus", self.thr,
               ("nicht verfuegbar" if self.md is None else ("%s (MD <= %.3f)" % ("an" if self.md_filter else "aus", self.md_max))),
               "an" if self.zoom else "aus", *self.cur, self.fa[tuple(self.cur)],
               "ja" if self.brain[tuple(self.cur)] else "nein", self.msg, textwrap.fill(self.out_path, 44, break_long_words=True, break_on_hyphens=False)))
        if draw:
            self.fig.canvas.draw_idle()

    # ---- Malen
    def view_of(self, ax):
        return self.axs.index(ax) if ax in self.axs else None

    def stamp(self, v, a, b, value):
        aa, bb = VIEW_AXES[v]
        pos = self.cur.copy(); pos[aa], pos[bb] = a, b
        if self.mode3d:
            idx = pos[None, :] + sphere_offsets(self.r)
        else:
            o = disc_offsets(self.r); idx = np.tile(self.cur, (len(o), 1)); idx[:, aa] = a + o[:, 0]; idx[:, bb] = b + o[:, 1]
        ok = np.all((idx >= 0) & (idx < np.array(self.shape)), axis=1)
        idx = idx[ok]
        ok = self.brain[tuple(idx.T)]
        if value and self.filter:
            ok &= self.fa[tuple(idx.T)] >= self.thr
        if value and self.md_filter and self.md is not None:
            ok &= self.md[tuple(idx.T)] <= self.md_max
        idx = idx[ok]
        flat = np.ravel_multi_index(tuple(idx.T), self.shape)
        ch = self.mflat[flat] != value
        flat = np.unique(flat[ch])
        if len(flat):
            self.mflat[flat] = value
            self.stroke.append((flat, value))

    def stamp_line(self, v, p0, p1, value):
        d = np.hypot(p1[0] - p0[0], p1[1] - p0[1]); n = max(1, int(np.ceil(d / max(0.5, self.r / 2))))
        for t in np.linspace(0, 1, n + 1):
            self.stamp(v, int(round(p0[0] + (p1[0] - p0[0]) * t)), int(round(p0[1] + (p1[1] - p0[1]) * t)), value)

    def push(self, rec):
        if rec:
            self.undo_stack.append(rec)
            if len(self.undo_stack) > 300:
                self.undo_stack.pop(0)

    def on_press(self, e):
        v = self.view_of(e.inaxes)
        if v is None or e.xdata is None:
            return
        self.active = v
        a, b = int(round(e.xdata)), int(round(e.ydata))
        aa, bb = VIEW_AXES[v]
        if e.button == 2:
            self.cur[aa], self.cur[bb] = np.clip(a, 0, self.shape[aa] - 1), np.clip(b, 0, self.shape[bb] - 1)
            self.msg = "Fadenkreuz gesetzt."; self.refresh(); return
        if e.button in (1, 3):
            self.painting = (v, e.button == 1, (a, b)); self.stroke = []
            self.stamp(v, a, b, e.button == 1); self.refresh()

    def on_motion(self, e):
        v = self.view_of(e.inaxes)
        if v is not None and v != self.active and self.painting is None:
            self.active = v; self.refresh()
        if self.painting is None or e.inaxes is None or e.xdata is None or self.view_of(e.inaxes) != self.painting[0]:
            return
        a, b = int(round(e.xdata)), int(round(e.ydata))
        v, value, last = self.painting
        self.stamp_line(v, last, (a, b), value)
        self.painting = (v, value, (a, b)); self.refresh()

    def on_release(self, e):
        if self.painting is not None:
            self.push(self.stroke); self.stroke = None; self.painting = None
            self.msg = "Strich beendet."; self.refresh()

    def on_scroll(self, e):
        v = self.view_of(e.inaxes)
        if v is None:
            return
        step = 5 if (e.key or "") in ("control", "ctrl") else 1
        self.active = v; self.shift_slice(v, step if e.button == "up" else -step)

    def shift_slice(self, v, d):
        self.cur[v] = int(np.clip(self.cur[v] + d, 0, self.shape[v] - 1)); self.refresh()

    # ---- Tasten
    def on_key(self, e):
        k = e.key or ""
        if k in ("up", "down", "shift+up", "shift+down"):
            self.shift_slice(self.active, (5 if "shift" in k else 1) * (1 if k.endswith("up") else -1)); return
        if k in ("+", "=", "shift+=", "plus"):
            self.r = min(12.0, self.r + 0.5)
        elif k in ("-", "_", "minus"):
            self.r = max(0.5, self.r - 0.5)
        elif k == "b":
            self.mode3d = not self.mode3d
        elif k == "f":
            self.filter = not self.filter
        elif k == ",":
            self.thr = max(0.0, self.thr - 0.025)
        elif k == ".":
            self.thr = min(1.0, self.thr + 0.025)
        elif k == "d":
            if self.md is None:
                self.msg = "Keine MD-Karte vorhanden (maps/md.nii.gz fehlt)."
            else:
                self.md_filter = not self.md_filter
        elif k == "k" and self.md is not None:
            self.md_max *= 0.9
        elif k == "l" and self.md is not None:
            self.md_max /= 0.9
        elif k == "m":
            self.under = (self.under + 1) % len(self.names)
        elif k == "[":
            self.vmax[self.names[self.under]] *= 0.85
        elif k == "]":
            self.vmax[self.names[self.under]] /= 0.85
        elif k == "z":
            self.zoom = not self.zoom
        elif k in ("u", "ctrl+z"):
            if self.undo_stack:
                rec = self.undo_stack.pop()
                for flat, value in rec:
                    self.mflat[flat] = not value
                self.msg = "Rueckgaengig gemacht."
            else:
                self.msg = "Nichts rueckgaengig zu machen."
        elif k == "i":
            new, n_drawn, gaps = interpolate_axis(self.mask, self.brain, self.active)
            flat = np.flatnonzero(new.reshape(-1))
            if len(flat):
                self.mflat[flat] = True; self.push([(flat, True)])
            self.msg = "Aufgefuellt entlang Achse %s: %d gezeichnete Schichten, %d Voxel neu%s." % ("ijk"[self.active], n_drawn, len(flat), (", Luecken > 8 Schichten nicht gefuellt: %s" % gaps) if gaps else "")
        elif k == "x":
            sl = [slice(None)] * 3; sl[self.active] = self.cur[self.active]
            part = np.zeros(self.shape, bool); part[tuple(sl)] = self.mask[tuple(sl)]
            flat = np.flatnonzero(part.reshape(-1))
            if len(flat):
                self.mflat[flat] = False; self.push([(flat, False)])
            self.msg = "Schicht geleert (%d Voxel)." % len(flat)
        elif k == "s":
            self.save()
        elif k == "q":
            self.save(); self.plt.close(self.fig); return
        else:
            return
        self.refresh()

    def save(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.out_path)), exist_ok=True)
        hdr = self.header.copy(); hdr.set_data_dtype(np.uint8)
        nib.save(nib.Nifti1Image(self.mask.astype(np.uint8), self.aff, hdr), self.out_path)
        self.saved_count = int(self.mask.sum()); self.msg = "Gespeichert: %d Voxel -> %s" % (self.saved_count, self.out_path)
        self.refresh(draw=False)
        print(self.msg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--rotations", nargs="+", default=["0Grad", "30Grad", "120Grad"])
    ap.add_argument("--axis", default="y", choices=["x", "y", "z"], help="Drehachse im Scannerraum")
    ap.add_argument("--mask", default="", help="vorhandene Maske der Referenz weiterbearbeiten (NIfTI auf dem Gitter der FA-Karte)")
    ap.add_argument("--fa-filter", type=float, default=0.25, help="Start-Schwelle des FA-Filters beim Malen")
    ap.add_argument("--md-mult", type=float, default=2.0, help="MD-Filter: Grenze = Faktor x Median der MD in der weissen Substanz (FA >= 0.4)")
    ap.add_argument("--md-max", type=float, default=None, help="MD-Filter: absolute Grenze in 1e-3 mm2/s (ueberschreibt --md-mult)")
    ap.add_argument("--no-gui", action="store_true", help="kein Fenster: nur die Maske (--mask) auf die anderen Rotationen uebertragen")
    ap.add_argument("--no-transfer", action="store_true", help="nur malen und speichern")
    ap.add_argument("--out", default="ccmask_manual")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rots = a.rotations; noms = [float(re.match(r"(-?\d+(?:\.\d+)?)", r).group(1)) for r in rots]
    axis = np.eye(3)["xyz".index(a.axis)]
    mask_path = os.path.join(a.out, "ccmask_%s_%s.nii.gz" % (a.case, rots[0]))

    a0 = Acq(os.path.join(a.results, a.case, rots[0]))
    if a.mask:
        m0 = nib.load(a.mask).get_fdata() > 0
        if m0.shape != a0.fa.shape:
            raise SystemExit("--mask hat ein anderes Gitter als die FA-Karte der Referenz")
    elif os.path.exists(mask_path):
        m0 = nib.load(mask_path).get_fdata() > 0
        print("Vorhandene Maske weiterbearbeitet: %s (%d Voxel)" % (mask_path, m0.sum()))
    else:
        m0 = np.zeros(a0.fa.shape, bool)

    if not a.no_gui:
        import matplotlib
        import matplotlib.pyplot as plt
        be = matplotlib.get_backend().lower()
        if "agg" in be and "qt" not in be and "tk" not in be and "gtk" not in be and "wx" not in be and "macosx" not in be:
            raise SystemExit("Kein grafisches Backend fuer Matplotlib gefunden (Backend: %s). Auf dem Rechner mit Bildschirm starten und ggf. "
                             "'conda install -c conda-forge tk' (oder pyqt) installieren." % matplotlib.get_backend())
        maps = {"FA": a0.fa}
        for nm, f in (("b0", "b0_mean"), ("MD", "md"), ("CL", "cl")):
            p = os.path.join(a.results, a.case, rots[0], "maps", f + ".nii.gz")
            if os.path.exists(p):
                arr = np.nan_to_num(nib.load(p).get_fdata())
                arr = arr.reshape(a0.fa.shape) if arr.ndim > 3 else arr
                maps[nm] = arr * 1e3 if nm == "MD" else arr          # MD in 1e-3 mm2/s
        painter = Painter(maps, a0.mask, m0, a0.aff, a0.header, a, mask_path)
        plt.show()
        painter.save()
        m0 = painter.mask
    else:
        if not m0.any():
            raise SystemExit("--no-gui braucht eine Maske (--mask)")
        m0 = m0 & a0.mask
        hdr = a0.header.copy(); hdr.set_data_dtype(np.uint8)
        nib.save(nib.Nifti1Image(m0.astype(np.uint8), a0.aff, hdr), mask_path)

    if a.no_transfer:
        return
    if m0.sum() == 0:
        raise SystemExit("Die Maske ist leer, nichts zu uebertragen.")

    # ---------------- Uebertragung
    print("\nUebertrage die Maske (%d Voxel) auf die anderen Rotationen (Registrierung allein aus der FA; kann einige Minuten dauern) ..." % m0.sum())
    masks, reg, far = {rots[0]: m0}, {}, {}
    acq = {rots[0]: a0}
    for r, ph in zip(rots[1:], noms[1:]):
        a1 = Acq(os.path.join(a.results, a.case, r)); acq[r] = a1
        (al, tr, sc, start), allres = find_rotation(a0, a1, axis, ph)
        al = float(((al + 180.0) % 360.0) - 180.0)             # Winkel in (-180, 180] anzeigen
        R = rodrigues(axis, al)
        W1 = apply_affine(a1.aff, a1.idx)
        W0 = (R.T @ (W1 - a0.com - tr).T).T + a0.com
        inm = a0.sample(m0.astype(np.float32), W0, order=0) > 0.5
        vol1 = np.zeros(a1.fa.shape, bool); vol1[tuple(a1.idx[inm].T)] = True
        hdr = a1.header.copy(); hdr.set_data_dtype(np.uint8)
        nib.save(nib.Nifti1Image(vol1.astype(np.uint8), a1.aff, hdr), os.path.join(a.out, "ccmask_%s_%s.nii.gz" % (a.case, r)))
        masks[r] = vol1
        vox0 = np.rint(apply_affine(a0.inv, W0[inm])).astype(int)
        okb = np.all((vox0 >= 0) & (vox0 < np.array(a0.fa.shape)), axis=1)
        f0, f1 = a0.fa[tuple(vox0[okb].T)], a1.fa[tuple(a1.idx[inm][okb].T)]
        far[r] = float(np.corrcoef(f0, f1)[0, 1]) if len(f0) > 50 else float("nan")
        reg[r] = (al, tr, sc, start, allres)

    print("\nFall %s: Balken-Maske von Hand gemalt (0 Grad) und uebertragen (V1 wurde nicht gelesen)" % a.case)
    print("%-9s%9s%12s%11s%12s%12s%26s%12s" % ("Rotation", "Voxel", "Volumen mm3", "FA Balken", "Regist.", "Bildaehnl.", "Verschiebung (mm)", "FA-Korr."))
    for r in rots:
        m = masks[r]; aq = acq[r]
        row = "%-9s%9d%12.0f%11.2f" % (r, m.sum(), m.sum() * abs(np.linalg.det(aq.aff[:3, :3])), aq.fa[m].mean())
        if r == rots[0]:
            print(row + "%12s%12s%26s%12s" % ("-", "-", "-", "-"))
        else:
            al, tr, sc, start, allres = reg[r]
            print(row + "%12.2f%12.3f%26s%12.2f" % (al, sc, "(%+.1f, %+.1f, %+.1f)" % tuple(tr), far[r]))
    for r in rots[1:]:
        al, tr, sc, start, allres = reg[r]
        print("  %s: Vorzeichen-Suche, Start -> Endwinkel (Bildaehnlichkeit): %s; gewaehlt %.2f Grad"
              % (r, "; ".join("%+.0f -> %.1f (%.3f)" % (x[3], ((x[0] + 180.0) % 360.0) - 180.0, x[2]) for x in allres), al))
    print("FA-Korr. = Korrelation der FA zwischen zugeordneten Voxeln der Maske (V1-freie Kontrolle der Uebertragung; nahe 1 ist gut).")

    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(len(rots), 3, figsize=(13, 4.2 * len(rots)))
    axs = np.atleast_2d(axs)
    for k, r in enumerate(rots):
        aq = acq[r]; m = masks[r]; ii = np.argwhere(m)
        if len(ii) == 0:
            continue
        cc = np.rint(ii.mean(0)).astype(int)
        for jx in range(3):
            sl_fa = np.take(aq.fa, cc[jx], axis=jx); sl_m = np.take(m, cc[jx], axis=jx)
            axs[k, jx].imshow(sl_fa.T, origin="lower", cmap="gray", vmin=0, vmax=0.8)
            axs[k, jx].imshow(np.ma.masked_where(~sl_m.T, sl_m.T), origin="lower", cmap="autumn", alpha=0.6)
            axs[k, jx].set_title("%s: Voxelschnitt %s=%d" % (r, "ijk"[jx], cc[jx]), fontsize=9)
    qc = os.path.join(a.out, "ccmask_uebertragung_%s.png" % a.case)
    fig.tight_layout(); fig.savefig(qc, dpi=85)
    json.dump(dict(parameter=vars(a), registrierung={r: dict(winkel=x[0], verschiebung_mm=list(x[1]), aehnlichkeit=x[2], fa_korrelation=far[r]) for r, x in reg.items()}),
              open(os.path.join(a.out, "ccmask_parameter_%s.json" % a.case), "w"), indent=1)
    print("\nMasken: %s/ccmask_%s_<Rotation>.nii.gz (Gitter von V1 der jeweiligen Aufnahme)\nKontrollbild: %s" % (os.path.abspath(a.out), a.case, qc))


if __name__ == "__main__":
    main()
