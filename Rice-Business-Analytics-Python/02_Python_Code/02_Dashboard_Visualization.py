
"""
Rice-Business-Analytics
Author  : Revanth Narindi
Stack   : Python | Pandas | NumPy | Matplotlib  (all widgets, dropdowns, slicers,
          glass tooltips and navigation are drawn with Matplotlib itself)

Run     : python rice_analysis_dashboard_final.py    (CSV found automatically)
          python rice_analysis_dashboard_final.py "path\\to\\rice_market_cleaned.csv"

Interaction guide
  * Sidebar  : page navigation + Year / Month dropdowns + Region / Rice / Trade slicers
  * Click any bar, region card, month, quarter, heat-map cell or box  -> cross-filters ALL charts
    (click the same item again to clear it; hold CTRL/SHIFT to select several)
  * Hover any chart                                                   -> glass tooltip
  * "CLEAR ALL SLICERS" button resets every filter
  * Keyboard : LEFT / RIGHT = previous / next page, ESC = close dropdown, C = clear slicers
"""
import sys
from pathlib import Path
import textwrap

import numpy as np
import pandas as pd
import matplotlib

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap, to_rgb, to_rgba
from matplotlib.patches import Ellipse, FancyBboxPatch, Rectangle
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import Bbox

# =====================================================================================
# CONFIGURATION
# =====================================================================================
CSV_NAME = r"C:\Users\ilove\Desktop\POWERE BI  PROJECTS\Rice Data\rice_market_cleaned.csv"

# ---- colour system (dark "glass" theme) ----------------------------------------------
BG = "#050a16"
CARD = "#101c36"
TXT = "#f1f5f9"
MUTED = "#9fb0c8"
GREEN = "#2ee6a6"      # surplus / good
RED = "#ff5c7a"        # shortage / bad
AMBER = "#fbbf24"      # warning / watch
DEM = "#38bdf8"        # demand  (sky blue)
SUP = "#a78bfa"        # supply  (violet)
PRC = "#fbbf24"        # price   (amber)
REG_COL = {"North": "#38bdf8", "South": "#f472b6", "East": "#fb923c", "West": "#2dd4bf"}
RICE_COL = {"Basmati": "#fde047", "Brown": "#d28b4f", "Jasmine": "#c084fc", "White": "#e2e8f0"}
TRADE_COL = {"Import": "#38bdf8", "Export": "#fb923c"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def pick_font_family():
    have = {f.name for f in fm.fontManager.ttflist}
    fam = [n for n in ("Segoe UI", "Inter", "Calibri", "Arial") if n in have]
    fam.append("DejaVu Sans")                      # always available with matplotlib
    if "Segoe UI Symbol" in have:
        fam.insert(1 if fam[0] != "DejaVu Sans" else 0, "Segoe UI Symbol")
    return fam


def pick_semibold():
    """Return (font family list, weight) that renders as SEMI-BOLD.
    Uses the real 'Semibold' face when installed (Segoe UI Semibold on Windows); otherwise the nearest weight (bold)."""
    have = {f.name for f in fm.fontManager.ttflist}
    for face in ("Segoe UI Semibold", "Inter SemiBold"):
        if face in have:
            return [face, "DejaVu Sans"], "normal"      # the face itself is already semi-bold
    base = [n for n in ("Segoe UI", "Inter", "Calibri", "Arial") if n in have]
    return base + ["DejaVu Sans"], "bold"


def human(v):
    if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)):
        return "-"
    a = abs(v)
    if a >= 1e6:
        return f"{v / 1e6:.2f}M"
    if a >= 1e3:
        return f"{v / 1e3:.1f}K"
    return f"{v:.0f}"


def find_file(name, extra_dirs=()):
    """Resolve a CSV path without using os; Path is part of Python's standard library."""
    candidate = Path(name).expanduser()
    if candidate.is_file():
        return str(candidate)
    here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    search_dirs = [here, Path.cwd(),
                   Path("/mnt/user-data/uploads"), *[Path(d) for d in extra_dirs]]
    for folder in search_dirs:
        path = folder / name
        if path.is_file():
            return str(path)
    return None


# =====================================================================================
# DATA MODEL  (validation, cleaning, feature preparation)
# =====================================================================================
class DataModel:
    def __init__(self, path):
        raw = pd.read_csv(path)
        a = {"rows_raw": len(raw),
             "missing": int(raw.isna().sum().sum()),
             "dup_rows": int(raw.duplicated().sum()),
             "dup_ids": int(raw["Rice_ID"].duplicated().sum())}
        df = raw.drop_duplicates().drop_duplicates("Rice_ID").copy()
        for c in ("Region", "Rice_Type", "Import_Export"):
            df[c] = df[c].astype(str).str.strip().str.title()
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        num = ["Price_per_kg", "Demand_Tons", "Supply_Tons", "Rainfall_mm", "Temperature_C"]
        for c in num:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        n0 = len(df)
        df = df.dropna(subset=["Date", "Region", "Rice_Type", "Import_Export"] + num)
        df = df[(df.Price_per_kg > 0) & (df.Demand_Tons > 0) & (df.Supply_Tons > 0)]
        a["dropped_invalid"] = n0 - len(df)
        df = df.sort_values("Date").reset_index(drop=True)

        # re-derive calendar fields from the Date (guarantees consistency)
        df["Year"] = df.Date.dt.year
        df["Month_Number"] = df.Date.dt.month
        df["YM"] = df.Date.dt.to_period("M")
        df["YQ"] = df.Date.dt.to_period("Q")
        df["MD"] = df.Date.dt.month * 100 + df.Date.dt.day          # month-day code for like-for-like windows
        df["Short"] = df.Supply_Tons < df.Demand_Tons               # record-level shortage flag

        a["id_gaps"] = int(df.Rice_ID.max() - len(df))

        self.df, self.audit = df, a
        self.first, self.last = df.Date.min(), df.Date.max()
        self.years = sorted(df.Year.unique().tolist())
        self.regions = [r for r in ("North", "South", "East", "West") if r in set(df.Region)]
        self.rices = [r for r in ("Basmati", "Brown", "Jasmine", "White") if r in set(df.Rice_Type)]
        self.trades = [t for t in ("Import", "Export") if t in set(df.Import_Export)]
        # incomplete periods
        self.partial_ym, self.partial_yq = set(), set()
        if self.last < self.last + pd.offsets.MonthEnd(0):
            self.partial_ym.add(self.last.to_period("M"))
        if self.first.day > 1:
            self.partial_ym.add(self.first.to_period("M"))
        if self.last < self.last + pd.offsets.QuarterEnd(0):
            self.partial_yq.add(self.last.to_period("Q"))
        self.md_cut = self.last.month * 100 + self.last.day
        self.cut_label = f"{MONTHS[self.last.month - 1]} {self.last.day}"
        self.span = f"{MONTHS[self.first.month - 1]} {self.first.year} - {MONTHS[self.last.month - 1]} {self.last.year}"

    def print_audit(self):
        a = self.audit
        print("=" * 66)
        print(" DATA QUALITY AUDIT")
        print("=" * 66)
        print(f" Records loaded         : {a['rows_raw']}")
        print(f" Missing values         : {a['missing']}")
        print(f" Duplicate rows / IDs   : {a['dup_rows']} / {a['dup_ids']}")
        print(f" Invalid rows removed   : {a['dropped_invalid']}")
        print(f" Rice_ID gaps (unused)  : {a['id_gaps']}")
        print(f" Date range             : {self.first.date()} -> {self.last.date()}")
        print(f" Partial period         : {', '.join(str(p) for p in sorted(self.partial_ym)) or 'none'}")
        print("=" * 66)


# =====================================================================================
# DASHBOARD
# =====================================================================================
class Dashboard:
    NAV = [("01", "Introduction"), ("02", "Executive Overview"), ("03", "Regional Performance"),
           ("04", "Variety & Pricing"), ("05", "Trade & Climate")]
    TITLES = [("Project Introduction", "Rice-Business-Analytics  |  Python  -  Pandas  -  NumPy  -  Matplotlib"),
              ("Executive Market Overview", "Demand, supply, price and market position - with like-for-like comparison to the previous year"),
              ("Regional Market Performance", "North, South, East and West - demand, supply, price gaps and where to focus attention"),
              ("Rice Variety & Pricing Analysis", "Basmati, Brown, Jasmine and White - demand, availability and price behaviour"),
              ("Trade, Climate & Market Insights", "Import / export activity and the relationship between weather and the rice market")]
    DIMS = {"Year": "Year", "Month": "Month_Number", "Region": "Region", "Rice": "Rice_Type", "Trade": "Import_Export"}
    X0, CW = 0.212, 0.776          # content area (left, width)
    GAP = 0.008

    # ------------------------------------------------------------------ construction
    def __init__(self, model):
        self.D = model
        self.df = model.df
        self.page = 0
        self.f = {k: set() for k in self.DIMS}
        self.dd_open = None
        self.dd_geom = {}
        self.hits, self.ov_hits, self.ovl_artists, self.tip_artists = [], [], [], []
        self.content_axes = []
        self.tip = None
        self.bg_cache = None
        self._timer = None
        self._last_size = None
        self._cursor = None
        self.multi = False

        fam = pick_font_family()
        self.semi_family, self.semi_weight = pick_semibold()
        plt.rcParams.update({"font.family": fam, "font.weight": "bold", "axes.unicode_minus": False,
                             "toolbar": "None", "path.simplify": True,
                             "path.simplify_threshold": 1.0, "agg.path.chunksize": 10000,
                             "figure.max_open_warning": 0})
        for k in list(plt.rcParams.keys()):
            if k.startswith("keymap.") and k != "keymap.quit":
                plt.rcParams[k] = []
        self.fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=BG)
        try:
            self.fig.canvas.manager.set_window_title("Rice-Business-Analytics")
        except Exception:
            pass
        mk = lambda z: self.fig.add_axes([0, 0, 1, 1], zorder=z)
        self.ax_bg, self.ax_ui, self.ax_ov = mk(0), mk(5), mk(20)
        self.blit_ok = bool(getattr(self.fig.canvas, "supports_blit", False))
        self.ax_ov.set_visible(not self.blit_ok)
        self._bg_array = None

        c = self.fig.canvas
        c.mpl_connect("button_press_event", self.on_click)
        c.mpl_connect("motion_notify_event", self.on_move)
        c.mpl_connect("key_press_event", self.on_key)
        c.mpl_connect("draw_event", self.on_draw)
        c.mpl_connect("resize_event", self.on_resize)
        c.mpl_connect("figure_leave_event", lambda e: self.clear_tip())
        self.maximize()
        self.render()

    def maximize(self):
        try:
            mgr, b = self.fig.canvas.manager, matplotlib.get_backend().lower()
            if "tk" in b:
                mgr.window.state("zoomed")
            elif "qt" in b:
                mgr.window.showMaximized()
            elif "wx" in b:
                mgr.frame.Maximize(True)
        except Exception:
            pass

    # ------------------------------------------------------------------ helpers
    def fs(self, x):
        return x * self.sc

    def metrics(self):
        self.W, self.H = self.fig.get_size_inches()
        self.sc = max(0.55, min(self.W / 16.0, self.H / 9.0))
        self.asp = self.W / self.H

    def filt(self, skip=()):
        d = self.df
        for k, col in self.DIMS.items():
            if k not in skip and self.f[k]:
                d = d[d[col].isin(self.f[k])]
        return d

    def agg(self, d, by):
        g = d.groupby(by).agg(demand=("Demand_Tons", "sum"), supply=("Supply_Tons", "sum"),
                              price=("Price_per_kg", "mean"), n=("Rice_ID", "count"), short=("Short", "mean"))
        g["gap"] = g.supply - g.demand
        g["fill"] = g.supply / g.demand * 100
        g["gap_pct"] = g.gap / g.demand * 100
        return g

    def kp(self, d):
        n = len(d)
        if n == 0:
            return dict(demand=np.nan, supply=np.nan, gap=np.nan, fill=np.nan, price=np.nan, n=0, short=np.nan)
        dm, sp = d.Demand_Tons.sum(), d.Supply_Tons.sum()
        return dict(demand=dm, supply=sp, gap=sp - dm, fill=sp / dm * 100, price=d.Price_per_kg.mean(),
                    n=n, short=d.Short.mean() * 100)

    def sel(self, key, value):
        return (not self.f[key]) or (value in self.f[key])

    # ------------------------------------------------------------------ text measuring
    def text_w(self, s, size, weight=None, family=None):
        """Rendered width of a string as a fraction of the figure width."""
        try:
            r = self.fig.canvas.get_renderer()
            fp = fm.FontProperties(family=family or self.semi_family, weight=weight or self.semi_weight, size=self.fs(size))
            w, _, _ = r.get_text_width_height_descent(s, fp, False)
            return w / self.fig.bbox.width
        except Exception:
            return len(s) * 0.0062 * size / 9.0 * self.sc * 16.0 / self.W

    def wrap_px(self, text, size, max_w, weight=None, family=None):
        """Greedy word-wrap using the real rendered width, so text fills the space but never spills."""
        lines, cur = [], ""
        for word in text.split():
            trial = (cur + " " + word).strip()
            if cur and self.text_w(trial, size, weight, family) > max_w:
                lines.append(cur)
                cur = word
            else:
                cur = trial
        if cur:
            lines.append(cur)
        return lines

    # ------------------------------------------------------------------ primitives
    def txt(self, x, y, s, size=10, color=TXT, weight="bold", ha="left", va="center", z=6, **kw):
        return self.ax_ui.text(x, y, s, fontsize=self.fs(size), color=color, fontweight=weight,
                               ha=ha, va=va, zorder=z, clip_on=False, **kw)

    def rrect(self, ax, x, y, w, h, fc, ec=None, lw=0, rad=0.010, z=1):
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rad}",
                           mutation_aspect=self.asp, fc=fc, ec=ec if ec is not None else "none", lw=lw, zorder=z)
        ax.add_patch(p)
        return p

    def oval(self, ax, cx, cy, rw, fc="none", ec="none", lw=0, z=2):
        e = Ellipse((cx, cy), 2 * rw, 2 * rw * self.asp, fc=fc, ec=ec, lw=lw, zorder=z)
        ax.add_patch(e)
        return e

    def card(self, x, y, w, h, title=None, hint=None, selected=False, accent=None):
        ax = self.ax_bg
        self.rrect(ax, x + .002, y - .003, w, h, (0, 0, 0, .28), z=1)
        self.rrect(ax, x, y, w, h, to_rgba(CARD, .64),
                   ec=to_rgba(accent or "#ffffff", .85 if selected else .15), lw=1.8 if selected else 1.0, z=2)
        self.rrect(ax, x + .002, y + h * .56, w - .004, h * .42, (1, 1, 1, .035), rad=0.008, z=3)   # glass sheen
        if title:
            self.txt(x + .012, y + h - .024, title.upper(), 9.0, TXT)
        if hint:
            self.txt(x + w - .012, y + h - .024, hint, 7.2, MUTED, weight="normal", ha="right", style="italic")

    def inner(self, x, y, w, h, l=.047, r=.014, t=.085, b=.072):
        return [x + l, y + b, w - l - r, h - t - b]

    def new_ax(self, rect, grid="y"):
        ax = self.fig.add_axes(rect, zorder=2)
        ax.patch.set_alpha(0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=self.fs(8.3), length=0, pad=3)
        if grid:
            ax.grid(axis=grid, color="white", alpha=.08, lw=.8)
        ax.set_axisbelow(True)
        self.content_axes.append(ax)
        return ax

    def dbox(self, ax, x0, y0, x1, y1):
        pts = self.fig.transFigure.inverted().transform(ax.transData.transform([(x0, y0), (x1, y1)]))
        (a, b), (c, d) = pts
        return (min(a, c), min(b, d), max(a, c), max(b, d))

    def axbox(self, ax):
        p = ax.get_position()
        return (p.x0, p.y0, p.x1, p.y1)

    def reg(self, box, click=None, tip=None, hdr=False):
        self.hits.append(dict(box=box, click=click, tip=tip, hdr=hdr))

    def legend(self, xr, y, items, size=7.5):
        cx = xr
        for col, lab in reversed(items):
            self.txt(cx, y, lab, size, MUTED, ha="right")
            cx -= (len(lab) * 0.0056 * self.sc * 16 / self.W) + .004
            self.oval(self.ax_ui, cx - .002, y, .0036, fc=col, z=6)
            cx -= .016

    # ------------------------------------------------------------------ selection logic
    def select(self, dim, value, add=False):
        s = self.f[dim]
        if add or self.multi:
            s.symmetric_difference_update({value})
        elif s == {value}:
            s.clear()
        else:
            s.clear()
            s.add(value)
        self.update()

    def pick_period(self, year, month):
        if self.f["Year"] == {year} and self.f["Month"] == {month}:
            self.f["Year"].clear()
            self.f["Month"].clear()
        else:
            self.f["Year"] = {year}
            self.f["Month"] = {month}
        self.update()

    def pick_two(self, k1, v1, k2, v2):
        if self.f[k1] == {v1} and self.f[k2] == {v2}:
            self.f[k1].clear()
            self.f[k2].clear()
        else:
            self.f[k1], self.f[k2] = {v1}, {v2}
        self.update()

    def clear_all(self):
        for s in self.f.values():
            s.clear()
        self.dd_open = None
        self.update()


    def goto(self, i):
        self.page = i % 5
        self.dd_open = None
        self.update()

    def export_pdf(self):
        output = Path(__file__).resolve().with_name("Rice_Business_Analytics_Dashboard.pdf")
        page = self.page
        filters = {key: set(values) for key, values in self.f.items()}
        dd_open = self.dd_open
        blit_ok = self.blit_ok
        export_error = None

        try:
            self.blit_ok = False
            with PdfPages(output) as pdf:
                pdf.infodict()["Title"] = "Rice Business Analytics Dashboard"
                for values in self.f.values():
                    values.clear()
                page_bounds = []
                for page_number in range(5):
                    self.goto(page_number)
                    self.fig.canvas.draw()
                    page_bounds.append(self.fig.get_tightbbox(self.fig.canvas.get_renderer()))
                export_bounds = Bbox.union(page_bounds).padded(.05)
                for page_number in range(5):
                    self.goto(page_number)
                    self.fig.canvas.draw()
                    pdf.savefig(self.fig, dpi=300, bbox_inches=export_bounds)
        except Exception as exc:
            export_error = exc
        finally:
            for key, values in filters.items():
                self.f[key].clear()
                self.f[key].update(values)
            self.page = page
            self.dd_open = dd_open
            self.blit_ok = blit_ok
            try:
                self.render()
                self.fig.canvas.draw()
            except Exception as exc:
                if export_error is None:
                    export_error = exc

        if export_error is not None:
            print(f"PDF export failed: {export_error}")
            return
        print(f"PDF exported successfully: {output}")

    def update(self):
        self.render()
        self.fig.canvas.draw_idle()

    # ------------------------------------------------------------------ master render
    def render(self):
        self.metrics()
        self._last_size = (round(self.W, 2), round(self.H, 2))
        for ax in self.content_axes:
            ax.remove()
        self.content_axes = []
        for ax in (self.ax_bg, self.ax_ui, self.ax_ov):
            ax.clear()
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis("off")
            ax.patch.set_alpha(0)
        self.hits, self.ov_hits, self.ovl_artists, self.tip_artists = [], [], [], []
        self.tip = None
        self.draw_background()
        self.draw_sidebar()
        self.draw_header()
        d = self.filt()
        if self.page == 0:
            self.page1()
        elif d.empty:
            self.empty_state()
        else:
            [None, self.page2, self.page3, self.page4, self.page5][self.page]()
        self.rebuild_overlay()

    def draw_background(self):
        if self._bg_array is None:
            ny, nx = 160, 280
            yy, xx = np.mgrid[0:1:ny * 1j, 0:1:nx * 1j]
            img = np.ones((ny, nx, 3)) * np.array(to_rgb(BG))

            def blob(cx, cy, sx, sy, col, s):
                g = np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
                return g[..., None] * np.array(to_rgb(col)) * s
            img += blob(.96, .96, .36, .50, "#1d4ed8", .55) + blob(.04, .04, .38, .45, "#0f766e", .45)
            img += blob(.55, .50, .45, .40, "#4c1d95", .20) + blob(.92, .08, .28, .32, "#b45309", .16)
            self._bg_array = np.clip(img, 0, 1)
        self.ax_bg.imshow(self._bg_array, extent=[0, 1, 0, 1], origin="lower", aspect="auto",
                          zorder=0, interpolation="bilinear")
        self.ax_bg.set_xlim(0, 1)
        self.ax_bg.set_ylim(0, 1)

    # ------------------------------------------------------------------ sidebar
    def draw_sidebar(self):
        bg, ui = self.ax_bg, self.ax_ui
        self.rrect(bg, .007, .012, .190, .976, to_rgba("#0a1226", .80), ec=(1, 1, 1, .14), lw=1, rad=.014, z=2)
        self.oval(ui, .030, .950, .0125, fc=GREEN, z=6)
        self.txt(.030, .950, "R", 12, "#04221a", ha="center")
        self.txt(.050, .958, "Rice-Business-Analytics", 11.5)
        self.txt(.050, .936, "Interactive Dashboard", 8, MUTED)

        self.txt(.020, .903, "NAVIGATE", 7.5, MUTED)
        top = .893
        for i, (num, name) in enumerate(self.NAV):
            y = top - (i + 1) * .046 + .004
            on = i == self.page
            self.rrect(bg, .016, y, .172, .040, to_rgba(GREEN if on else "#ffffff", .20 if on else .045),
                       ec=to_rgba(GREEN if on else "#ffffff", .85 if on else .10), lw=1.2 if on else .8, rad=.008, z=4)
            if on:
                self.rrect(bg, .0185, y + .007, .0035, .026, GREEN, rad=.0015, z=5)
            self.txt(.030, y + .020, num, 9, GREEN if on else MUTED)
            self.txt(.052, y + .020, name, 9.2, TXT if on else "#c6d3e6")
            self.reg((.016, y, .188, y + .040), click=lambda i=i: self.goto(i))

        self.txt(.020, .652, "FILTERS & SLICERS", 7.5, MUTED)
        self.dropdown("Year", "YEAR", .016, .563, .172, .032, [(str(v), v) for v in self.D.years])
        self.dropdown("Month", "MONTH", .016, .495, .172, .032, [(m, i + 1) for i, m in enumerate(MONTHS)])
        self.slicer("Region", "REGION", .016, .469, .172, self.D.regions, REG_COL, 2)
        self.slicer("Rice", "RICE TYPE", .016, .337, .172, self.D.rices, RICE_COL, 2)
        self.slicer("Trade", "TRADE TYPE", .016, .205, .172, self.D.trades, TRADE_COL, 2)

        # CLEAR ALL
        y = .050
        self.rrect(bg, .016, y, .172, .046, to_rgba(RED, .24), ec=to_rgba(RED, .95), lw=1.4, rad=.010, z=4)
        self.txt(.102, y + .023, "CLEAR ALL SLICERS", 10, "#ffe4ea", ha="center")
        self.reg((.016, y, .188, y + .046), click=self.clear_all)

    def slicer(self, key, label, x, ytop, w, values, cmap, ncols):
        self.txt(x + .004, ytop, label, 7.2, MUTED)
        cw = (w - .008 * (ncols - 1)) / ncols
        for i, v in enumerate(values):
            r, c = divmod(i, ncols)
            cx, cy = x + c * (cw + .008), ytop - .014 - (r + 1) * .036 + .004
            on = v in self.f[key]
            col = cmap.get(v, GREEN)
            self.rrect(self.ax_bg, cx, cy, cw, .031, to_rgba(col, .30 if on else .06),
                       ec=to_rgba(col if on else "#ffffff", .95 if on else .15), lw=1.3 if on else .8, rad=.008, z=4)
            self.oval(self.ax_ui, cx + .011, cy + .0155, .0042, fc=col if on else "none", ec=col, lw=1.2, z=6)
            self.txt(cx + .022, cy + .0155, v, 8.6, TXT if on else "#c6d3e6")
            self.reg((cx, cy, cx + cw, cy + .031), click=lambda k=key, v=v: self.select(k, v, add=True))

    def dropdown(self, key, label, x, y, w, h, options):
        self.txt(x + .004, y + h + .014, label, 7.2, MUTED)
        s = self.f[key]
        on = bool(s)
        self.rrect(self.ax_bg, x, y, w, h, to_rgba(GREEN if on else "#ffffff", .15 if on else .06),
                   ec=to_rgba(GREEN if on else "#ffffff", .9 if on else .18), lw=1.2, rad=.008, z=4)
        if not s:
            summary = "All"
        else:
            labs = [l for l, v in options if v in s]
            summary = ", ".join(labs) if len(labs) <= 3 else f"{len(labs)} selected"
        self.txt(x + .010, y + h / 2, summary, 9, TXT if on else "#c6d3e6")
        self.txt(x + w - .012, y + h / 2, "\u25B4" if self.dd_open == key else "\u25BE", 9, MUTED, ha="right")
        self.dd_geom[key] = (x, y, w, h, options)
        self.reg((x, y, x + w, y + h), click=lambda k=key: self.dd_toggle(k), hdr=True)

    def dd_toggle(self, key):
        self.dd_open = None if self.dd_open == key else key
        self.rebuild_overlay()
        self.paint_overlay()

    def dd_pick(self, key, value):
        if value is None:
            self.f[key].clear()
        else:
            self.f[key].symmetric_difference_update({value})
        self.update()

    def rebuild_overlay(self):
        for a in self.ovl_artists:
            try:
                a.remove()
            except Exception:
                pass
        self.ovl_artists, self.ov_hits = [], []
        k = self.dd_open
        if not k or k not in self.dd_geom:
            return
        x, y, w, h, opts = self.dd_geom[k]
        items = [("All", None)] + opts
        ih = .029
        top = y - .004
        bh = len(items) * ih + .012
        ax = self.ax_ov
        add = self.ovl_artists.append
        add(ax.add_patch(FancyBboxPatch((x + .002, top - bh - .003), w, bh, boxstyle="round,pad=0,rounding_size=.008",
                                        mutation_aspect=self.asp, fc=(0, 0, 0, .45), ec="none", zorder=30)))
        add(ax.add_patch(FancyBboxPatch((x, top - bh), w, bh, boxstyle="round,pad=0,rounding_size=.008",
                                        mutation_aspect=self.asp, fc=to_rgba("#0c1630", .97),
                                        ec=to_rgba(GREEN, .8), lw=1.2, zorder=31)))
        for i, (lab, val) in enumerate(items):
            yy = top - .006 - (i + 1) * ih
            chosen = (not self.f[k]) if val is None else (val in self.f[k])
            if chosen:
                add(ax.add_patch(FancyBboxPatch((x + .005, yy + .002), w - .010, ih - .004,
                                                boxstyle="round,pad=0,rounding_size=.004", mutation_aspect=self.asp,
                                                fc=to_rgba(GREEN, .16), ec="none", zorder=32)))
            add(ax.add_patch(Rectangle((x + .012, yy + ih / 2 - .0075 / 1), .009, .0075 * self.asp * 1.0,
                                       fc=to_rgba(GREEN, .95) if chosen else "none",
                                       ec=to_rgba(GREEN if chosen else MUTED, .9), lw=1.1, zorder=33)))
            if chosen:
                add(ax.text(x + .0165, yy + ih / 2, "\u2713", fontsize=self.fs(7), color="#04221a", ha="center",
                            va="center", fontweight="bold", zorder=34))
            add(ax.text(x + .030, yy + ih / 2, lab, fontsize=self.fs(8.8), color=TXT if chosen else "#c6d3e6",
                        ha="left", va="center", fontweight="bold", zorder=34))
            self.ov_hits.append(dict(box=(x, yy, x + w, yy + ih), click=lambda k=k, v=val: self.dd_pick(k, v)))

    # ------------------------------------------------------------------ header
    def draw_header(self):
        t, s = self.TITLES[self.page]
        self.txt(self.X0, .958, t, 20)
        self.txt(self.X0, .926, s, 9.2, MUTED, weight="normal")
        parts = []
        names = {"Year": "Year", "Month": "Month", "Region": "Region", "Rice": "Rice", "Trade": "Trade"}
        for k, v in self.f.items():
            if v:
                vals = sorted(v)
                if k == "Month":
                    vals = [MONTHS[m - 1] for m in vals]
                parts.append(f"{names[k]}: {', '.join(str(x) for x in vals)}")
        self.txt(.988, .958, "  |  ".join(parts) if parts else "No slicers applied - showing all data", 8.6,
                 GREEN if parts else MUTED, ha="right")
        self.txt(.988, .930, "Click a chart element to cross-filter  -  hover for details", 7.6, MUTED, weight="normal",
                 ha="right")

    def empty_state(self):
        x, y, w, h = .40, .38, .40, .22
        self.card(x, y, w, h, selected=True, accent=RED)
        self.txt(x + w / 2, y + h * .70, "No records match the current slicers", 14, TXT, ha="center")
        self.txt(x + w / 2, y + h * .50, "Try removing a filter - or press the button below.", 9, MUTED, ha="center", weight="normal")
        self.rrect(self.ax_bg, x + w / 2 - .09, y + .035, .18, .05, to_rgba(RED, .28), ec=to_rgba(RED, .95), lw=1.3, z=4)
        self.txt(x + w / 2, y + .06, "CLEAR ALL SLICERS", 10, "#ffe4ea", ha="center")
        self.reg((x + w / 2 - .09, y + .035, x + w / 2 + .09, y + .085), click=self.clear_all)

    # ------------------------------------------------------------------ events
    def to_frac(self, ev):
        return ev.x / self.fig.bbox.width, ev.y / self.fig.bbox.height

    @staticmethod
    def inside(box, fx, fy):
        return box[0] <= fx <= box[2] and box[1] <= fy <= box[3]

    def top_hit(self, fx, fy, what):
        for h in reversed(self.hits):
            if h.get(what) is not None and self.inside(h["box"], fx, fy):
                return h
        return None

    def on_click(self, ev):
        if ev.button != 1 or ev.x is None:
            return
        fx, fy = self.to_frac(ev)
        self.multi = str(getattr(ev, "key", "") or "").lower() in ("control", "ctrl", "shift")
        if self.dd_open:
            for h in reversed(self.ov_hits):
                if self.inside(h["box"], fx, fy):
                    h["click"]()
                    return
            self.dd_open = None
            self.rebuild_overlay()
            h = self.top_hit(fx, fy, "click")
            if h and h.get("hdr"):
                h["click"]()
            else:
                self.paint_overlay()
            return
        h = self.top_hit(fx, fy, "click")
        if h:
            self.tip = None
            h["click"]()

    def on_move(self, ev):
        if ev.x is None:
            return
        fx, fy = self.to_frac(ev)
        if self.dd_open:
            if self.tip:
                self.clear_tip()
            self.set_cursor(any(self.inside(h["box"], fx, fy) for h in self.ov_hits))
            return
        self.set_cursor(self.top_hit(fx, fy, "click") is not None)
        h = self.top_hit(fx, fy, "tip")
        if h is None:
            self.clear_tip()
            return
        self.tip = (h["tip"], fx, fy)
        self.paint_overlay()

    def clear_tip(self):
        if self.tip is not None:
            self.tip = None
            self.paint_overlay()

    def set_cursor(self, hand):
        if hand == self._cursor:
            return
        self._cursor = hand
        try:
            from matplotlib.backend_tools import Cursors
            self.fig.canvas.set_cursor(Cursors.HAND if hand else Cursors.POINTER)
        except Exception:
            pass

    def on_key(self, ev):
        k = (ev.key or "").lower()
        if k == "right":
            self.goto(self.page + 1)
        elif k == "left":
            self.goto(self.page - 1)
        elif k == "escape" and self.dd_open:
            self.dd_open = None
            self.rebuild_overlay()
            self.paint_overlay()
        elif k == "c":
            self.clear_all()

    def on_resize(self, ev):
        if self._last_size == (round(ev.width / self.fig.dpi, 2), round(ev.height / self.fig.dpi, 2)):
            return
        if self._timer is None:
            self._timer = self.fig.canvas.new_timer(interval=250)
            self._timer.single_shot = True
            self._timer.add_callback(self.update)
        self._timer.stop()
        self._timer.start()

    def on_draw(self, ev):
        if not self.blit_ok:
            return
        self.bg_cache = self.fig.canvas.copy_from_bbox(self.fig.bbox)
        self.draw_overlay_artists()

    # ------------------------------------------------------------------ overlay painting (blit)
    def draw_overlay_artists(self):
        for a in self.ovl_artists:
            self.ax_ov.draw_artist(a)
        if self.tip:
            arts = self.make_tip(self.tip[0], self.tip[1], self.tip[2])
            for a in arts:
                self.ax_ov.draw_artist(a)
                a.remove()

    def paint_overlay(self):
        c = self.fig.canvas
        if self.blit_ok and self.bg_cache is not None:
            c.restore_region(self.bg_cache)
            self.draw_overlay_artists()
            c.blit(self.fig.bbox)
        elif not self.blit_ok:
            for a in self.tip_artists:
                try:
                    a.remove()
                except Exception:
                    pass
            self.tip_artists = self.make_tip(self.tip[0], self.tip[1], self.tip[2]) if self.tip else []
            c.draw_idle()

    def make_tip(self, spec, fx, fy):
        title, rows = spec() if callable(spec) else spec
        ax, arts = self.ax_ov, []
        r = self.fig.canvas.get_renderer()
        bw, bh = self.fig.bbox.width, self.fig.bbox.height

        def meas(t):
            b = t.get_window_extent(r)
            return b.width / bw, b.height / bh
        z = 40
        t_title = ax.text(0, 0, title, fontsize=self.fs(10.2), color=TXT, fontweight="bold", va="top", ha="left", zorder=z + 3)
        tw, th = meas(t_title)
        labs, vals, lw_, vw_, rh = [], [], 0, 0, 0
        for col, lab, val in rows:
            tl = ax.text(0, 0, lab, fontsize=self.fs(8.6), color=MUTED if val is not None else TXT, fontweight="bold",
                         va="center", ha="left", zorder=z + 3)
            a, b = meas(tl)
            lw_, rh = max(lw_, a), max(rh, b)
            tv = None
            if val is not None:
                tv = ax.text(0, 0, val, fontsize=self.fs(8.8), color=TXT, fontweight="bold", va="center", ha="right", zorder=z + 3)
                a2, b2 = meas(tv)
                vw_, rh = max(vw_, a2), max(rh, b2)
            labs.append(tl)
            vals.append(tv)
        padx, pady, dot = .011, .014, .014
        row_h = rh * 1.55
        has_val = any(v is not None for v in vals)
        w = max(tw, dot + lw_ + (.016 + vw_ if has_val else 0)) + 2 * padx
        h = 2 * pady + th + .008 + row_h * len(rows)
        left, top = fx + .014, fy - .012
        if left + w > .995:
            left = fx - .014 - w
        if top - h < .008:
            top = fy + .014 + h
        if top > .995:
            top = .995
        acc = next((c for c, _, _ in rows if c), GREEN)
        mk = lambda p: (ax.add_patch(p), arts.append(p))
        mk(FancyBboxPatch((left + .003, top - h - .004), w, h, boxstyle="round,pad=0,rounding_size=.009",
                          mutation_aspect=self.asp, fc=(0, 0, 0, .40), ec="none", zorder=z))
        mk(FancyBboxPatch((left, top - h), w, h, boxstyle="round,pad=0,rounding_size=.009", mutation_aspect=self.asp,
                          fc=(.07, .12, .24, .84), ec=(1, 1, 1, .34), lw=1.1, zorder=z + 1))
        mk(FancyBboxPatch((left + .002, top - h * .5), w - .004, h * .47, boxstyle="round,pad=0,rounding_size=.007",
                          mutation_aspect=self.asp, fc=(1, 1, 1, .075), ec="none", zorder=z + 2))
        mk(FancyBboxPatch((left + .012, top - .0035), w - .024, .0035, boxstyle="round,pad=0,rounding_size=.0015",
                          mutation_aspect=self.asp, fc=to_rgba(acc, .95), ec="none", zorder=z + 2))
        t_title.set_position((left + padx, top - pady))
        arts.append(t_title)
        y0 = top - pady - th - .008
        for i, ((col, lab, val), tl, tv) in enumerate(zip(rows, labs, vals)):
            yc = y0 - row_h * (i + .5)
            if col:
                e = Ellipse((left + padx + .003, yc), .0065, .0065 * self.asp, fc=col, ec="none", zorder=z + 3)
                ax.add_patch(e)
                arts.append(e)
            tl.set_position((left + padx + (dot if col or val is not None else 0), yc))
            arts.append(tl)
            if tv is not None:
                tv.set_position((left + w - padx, yc))
                arts.append(tv)
        return arts

    # ------------------------------------------------------------------ reusable components
    def std_rows(self, r):
        gc = GREEN if r.gap >= 0 else RED
        return [(DEM, "Demand", f"{r.demand:,.0f} t"), (SUP, "Supply", f"{r.supply:,.0f} t"),
                (gc, "Net gap", f"{r.gap:+,.0f} t ({r.gap_pct:+.1f}%)"), (gc, "Coverage", f"{r.fill:.1f}%"),
                (PRC, "Avg price", f"{r.price:.2f} /kg"), (None, "Records", f"{int(r.n):,}")]

    def kpi(self, x, y, w, h, label, value, vcol, sub, scol, accent, click=None, tip=None, selected=False):
        self.card(x, y, w, h, selected=selected, accent=accent)
        self.rrect(self.ax_bg, x + .008, y + .016, .0035, h - .032, to_rgba(accent, .95), rad=.0015, z=4)
        self.txt(x + .020, y + h - .026, label.upper(), 7.4, MUTED)
        self.txt(x + .020, y + h * .50, value, 19, vcol)
        self.txt(x + .020, y + .024, sub, 7.4, scol)
        if click or tip:
            self.reg((x, y, x + w, y + h), click=click, tip=tip)

    def delta(self, cur, prev, good_up=True, pts=False, tag=""):
        if prev is None or cur is None or np.isnan(prev) or np.isnan(cur) or (not pts and prev == 0):
            return "No prior-year data", MUTED
        ch = (cur - prev) if pts else (cur - prev) / prev * 100
        if abs(ch) < 0.05:
            return f"= flat {tag}", MUTED
        up = ch > 0
        good = up == good_up
        unit = " pts" if pts else "%"
        return f"{'\u25B2' if up else '\u25BC'} {abs(ch):.1f}{unit} {tag}", GREEN if good else RED

    def yoy(self):
        base = self.filt(skip=("Year",))
        ys = sorted(self.f["Year"]) or self.D.years
        cur = max(ys)
        prev = cur - 1
        if prev not in self.D.years:
            return None
        cut = self.D.md_cut if cur == self.D.last.year else 1231
        c = base[(base.Year == cur) & (base.MD <= cut)]
        p = base[(base.Year == prev) & (base.MD <= cut)]
        lab = f"vs {prev} (to {self.D.cut_label})" if cur == self.D.last.year else f"vs {prev}"
        return dict(cur=cur, prev=prev, c=self.kp(c), p=self.kp(p), lab=lab)

    def plot_series(self, ax, xs, ys, color, partial, lw=2.0, alpha=1.0, ms=3.2):
        ys = np.asarray(ys, float)
        pm = np.array([i in partial for i in range(len(xs))])
        solid = ys.copy()
        solid[pm] = np.nan
        ax.plot(xs, solid, color=color, lw=lw, marker="o", ms=ms, alpha=alpha, solid_capstyle="round", zorder=4)
        for i in np.where(pm)[0]:
            if i > 0 and not np.isnan(ys[i]) and not np.isnan(ys[i - 1]):
                ax.plot([i - 1, i], [ys[i - 1], ys[i]], color=color, lw=lw, ls=(0, (3, 2)), alpha=alpha, zorder=4)
            if not np.isnan(ys[i]):
                ax.plot(i, ys[i], marker="o", ms=ms + 2.5, mfc="none", mec=color, mew=1.6, alpha=alpha, zorder=5)

    def monthly(self, d):
        idx = pd.period_range(self.D.first.to_period("M"), self.D.last.to_period("M"), freq="M")
        return idx, self.agg(d, "YM").reindex(idx)

    def quarterly(self, d):
        idx = pd.period_range(self.D.first.to_period("Q"), self.D.last.to_period("Q"), freq="Q")
        return idx, self.agg(d, "YQ").reindex(idx)

    def shade_period(self, ax, idx, ylo, yhi, quarter=False):
        sy, sm = self.f["Year"], self.f["Month"]
        if not sy and not sm:
            return
        for i, p in enumerate(idx):
            ok_y = (not sy) or p.year in sy
            ok_m = quarter or (not sm) or p.month in sm
            if ok_y and ok_m:
                ax.axvspan(i - .5, i + .5, color="white", alpha=.09, lw=0, zorder=1)

    def period_regions(self, ax, idx, tipfn, quarter=False):
        ylo, yhi = ax.get_ylim()
        for i, p in enumerate(idx):
            box = self.dbox(ax, i - .5, ylo, i + .5, yhi)
            click = (lambda p=p: self.select("Year", p.year)) if quarter else (lambda p=p: self.pick_period(p.year, p.month))
            self.reg(box, click=click, tip=lambda i=i, p=p: tipfn(i, p))

    # generic grouped bars ------------------------------------------------------------
    def grouped_bars(self, x, y, w, h, title, cats, series, selfn, click, tipfn, valfmt, hint="click a bar to filter",
                     alphafn=None, ytop=1.20):
        self.card(x, y, w, h, title, hint)
        ax = self.new_ax(self.inner(x, y, w, h))
        n, m = len(cats), len(series)
        bw = .78 / m
        xs = np.arange(n)
        vmax = np.nanmax([np.nanmax(s[1]) for s in series]) if n else 1
        ax.set_xlim(-.6, n - .4)
        ax.set_ylim(0, vmax * ytop)
        for j, (lab, vals, col) in enumerate(series):
            for i, c in enumerate(cats):
                v = vals[i]
                if v is None or np.isnan(v):
                    continue
                al = (1.0 if selfn(c) else .28) * (alphafn(c, lab) if alphafn else 1.0)
                ax.bar(xs[i] + (j - (m - 1) / 2) * bw, v, bw * .90, color=col, alpha=al, zorder=3)
                ax.text(xs[i] + (j - (m - 1) / 2) * bw, v + vmax * .015, valfmt(v), ha="center", va="bottom",
                        fontsize=self.fs(7.2), color=TXT, alpha=max(al, .45))
        ax.set_xticks(xs)
        ax.set_xticklabels([str(c) for c in cats])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: human(v)))
        self.legend(x + w - .012, y + h - .052, [(s[2], s[0]) for s in series])
        ylo, yhi = ax.get_ylim()
        for i, c in enumerate(cats):
            self.reg(self.dbox(ax, i - .5, ylo, i + .5, yhi), click=lambda c=c: click(c), tip=lambda c=c: tipfn(c))
        return ax

    def hbar_chart(self, x, y, w, h, title, cats, vals, colors, labfmt, selfn, click, tipfn, ref=None,
                   reflab="", hint="click a bar to filter", l=.075):
        self.card(x, y, w, h, title, hint)
        ax = self.new_ax(self.inner(x, y, w, h, l=l, r=.016, t=.09, b=.06), grid="x")
        n = len(cats)
        ys = np.arange(n)[::-1]
        v = np.array(vals, float)
        vmax = np.nanmax(np.abs(v)) if n else 1
        lo = min(0, np.nanmin(v) * 1.45)
        hi = max(0, np.nanmax(v) * 1.45) if np.nanmax(v) > 0 else vmax * .25
        hi = max(hi, vmax * 1.45) if lo == 0 else hi
        ax.set_xlim(lo, hi)
        ax.set_ylim(-.6, n - .4)
        for i, c in enumerate(cats):
            if np.isnan(v[i]):
                continue
            al = 1.0 if selfn(c) else .28
            ax.barh(ys[i], v[i], height=.58, color=colors[i], alpha=al, zorder=3)
            off = (hi - lo) * .012
            ax.text(v[i] + (off if v[i] >= 0 else -off), ys[i], labfmt(c, v[i]), ha="left" if v[i] >= 0 else "right",
                    va="center", fontsize=self.fs(7.6), color=TXT, alpha=max(al, .5))
        ax.set_yticks(ys)
        ax.set_yticklabels(cats)
        if lo < 0:
            ax.axvline(0, color=MUTED, lw=1, zorder=2)
        if ref is not None:
            ax.axvline(ref, color="white", lw=1.1, ls="--", alpha=.7, zorder=2)
            self.txt(x + w - .014, y + h - .055, reflab, 7, MUTED, weight="normal", ha="right")
        for i, c in enumerate(cats):
            self.reg(self.dbox(ax, lo, ys[i] - .5, hi, ys[i] + .5), click=lambda c=c: click(c), tip=lambda c=c: tipfn(c))
        return ax

    def entity_cards(self, dim, col, values, colors, y, h, mode):
        base = self.filt(skip=(dim,))
        g = self.agg(base, col).reindex(values)
        n = len(values)
        w = (self.CW - (n - 1) * self.GAP) / n
        avgp = g.price.dropna()
        for i, v in enumerate(values):
            x = self.X0 + i * (w + self.GAP)
            r = g.loc[v]
            on = v in self.f[dim]
            colr = colors[v]
            self.card(x, y, w, h, selected=on, accent=colr)
            self.oval(self.ax_ui, x + .016, y + h - .030, .0052, fc=colr, z=6)
            self.txt(x + .028, y + h - .030, v.upper(), 12)
            if r.n == 0 or np.isnan(r.demand):
                self.txt(x + .014, y + h / 2, "No data for current slicers", 8.5, MUTED)
                continue
            if mode == "region":
                st, sc = ("SHORTAGE", RED) if r.gap < 0 else ("SURPLUS", GREEN)
                m = [("Demand", f"{human(r.demand)} t", TXT), ("Supply", f"{human(r.supply)} t", TXT),
                     ("Net gap", f"{r.gap_pct:+.1f}%", sc), ("Avg price", f"{r.price:.2f}", PRC)]
            else:
                if r.price >= avgp.max():
                    st, sc = "PREMIUM", AMBER
                elif r.price <= avgp.min():
                    st, sc = "AFFORDABLE", GREEN
                else:
                    st, sc = "MID-RANGE", DEM
                cov = GREEN if r.fill >= 100 else RED
                m = [("Demand", f"{human(r.demand)} t", TXT), ("Supply", f"{human(r.supply)} t", TXT),
                     ("Coverage", f"{r.fill:.1f}%", cov), ("Avg price", f"{r.price:.2f}", PRC)]
            cw = .0075 * len(st) * .95 + .016
            self.rrect(self.ax_bg, x + w - cw - .010, y + h - .047, cw, .028, to_rgba(sc, .22), ec=to_rgba(sc, .9), lw=1, rad=.007, z=4)
            self.txt(x + w - cw / 2 - .010, y + h - .033, st, 7, sc, ha="center")
            for j, (lab, val, vc) in enumerate(m):
                cx = x + .016 + (j % 2) * (w / 2 - .004)
                cy = y + h - .082 - (j // 2) * .052
                self.txt(cx, cy, lab.upper(), 6.8, MUTED)
                self.txt(cx, cy - .024, val, 12.5, vc)
            self.reg((x, y, x + w, y + h), click=lambda v=v: self.select(dim, v),
                     tip=lambda r=r, v=v: (f"{v}", self.std_rows(r)))

    # =================================================================================
    # PAGE 1 - INTRODUCTION
    # =================================================================================
    def page1(self):
        X0 = self.X0
        center_w = self.CW
        SEMI = self.semi_family

        # ---------------- project banner ----------------
        self.card(X0, .790, center_w, .115, accent=GREEN)
        self.rrect(self.ax_bg, X0 + .008, .805, .0035, .085, to_rgba(GREEN, .95), rad=.0015, z=4)
        self.txt(X0 + .022, .868, "Rice-Business-Analytics", 20)
        self.txt(X0 + .022, .830, "Five-page rice market analytics solution", 11.2, MUTED,
                 weight=self.semi_weight, family=SEMI)
        self.txt(X0 + .022, .804, "Python  |  Pandas  |  NumPy  |  Matplotlib  |  Interactive analysis", 9.6, GREEN)

        # ---------------- complete project explanation ----------------
        card_y, card_h = .030, .735
        self.card(X0, card_y, center_w, card_h, "Complete project explanation",
                  "scope  |  method  |  business value", accent=GREEN)
        sections = [
            ("PROJECT OVERVIEW",
             f"This project is an interactive, five-page desktop analytics dashboard built to understand the rice market using {len(self.df):,} daily records from {self.D.span}. It brings demand, supply, price, regional performance, rice varieties, trade activity and climate indicators into one decision-support view."),
            ("BUSINESS CONTEXT & PROBLEM",
             "Rice availability and pricing change with regional demand, harvest supply, import and export activity, rainfall and temperature. Without one consolidated view, decision-makers may struggle to identify supply shortages, surplus regions, price movements and the markets that need attention."),
            ("PROJECT OBJECTIVES",
             "The analysis tracks demand, supply and average price over time; compares North, South, East and West; evaluates Basmati, Brown, Jasmine and White rice; examines import versus export patterns; and explores how rainfall and temperature move alongside market measures."),
            ("DATA PREPARATION & ANALYTICS",
             "The workflow loads the cleaned CSV with Pandas, standardises category fields, converts dates and numeric columns, validates required values, removes duplicate records and derives Year, Month, Quarter and shortage indicators. NumPy supports numerical calculations, while Pandas groupings produce the measures used throughout the dashboard."),
            ("DASHBOARD DESIGN & INTERACTION",
             "Five pages cover the project introduction, executive overview, regional performance, variety and pricing, and trade and climate. Year and Month dropdowns plus Region, Rice Type and Trade slicers filter the analysis. Selecting chart elements cross-filters related views; Clear All Slicers resets the selections, and hover tooltips provide supporting details."),
            ("KEY BUSINESS QUESTIONS",
             "Where does demand exceed supply? Which region or rice variety has the weakest supply coverage? How do average prices change over time? How do imports and exports differ? Are rainfall and temperature associated with changes in demand or supply?"),
            ("EXPECTED BUSINESS VALUE",
             "The dashboard helps users compare markets, identify shortages and surpluses, monitor price behaviour, prioritise procurement and distribution, and communicate findings through consistent KPIs and interactive visuals. It demonstrates an end-to-end analytics workflow from data preparation to business-facing reporting."),
        ]
        tx = X0 + .018                                   # text left edge
        max_w = (X0 + center_w - .018) - tx              # text now runs all the way to the right edge of the card
        top_y = card_y + card_h - .066
        avail = (top_y - (card_y + .026))
        H = self.H
        chosen = None
        for body_sz in (11.6, 11.2, 10.8, 10.4, 10.0, 9.6, 9.2, 8.8, 8.4):
            head_sz = body_sz + 1.2
            pitch = self.fs(body_sz) * 1.50 / 72.0 / H
            hpitch = self.fs(head_sz) * 1.65 / 72.0 / H
            wrapped = [self.wrap_px(par, body_sz, max_w) for _, par in sections]
            need = sum(hpitch + len(w) * pitch for w in wrapped)
            gap = self.fs(body_sz) * .55 / 72.0 / H
            need += gap * (len(sections) - 1)
            chosen = (body_sz, head_sz, pitch, hpitch, wrapped, gap, need)
            if need <= avail:
                break
        body_sz, head_sz, pitch, hpitch, wrapped, gap, need = chosen
        gap += max(0.0, min((avail - need) / (len(sections) - 1), .014))   # spread any spare room evenly
        cursor = top_y
        for (heading, _), lines in zip(sections, wrapped):
            self.txt(tx, cursor, heading, head_sz, GREEN)
            cursor -= hpitch
            for line in lines:
                self.txt(tx, cursor, line, body_sz, "#e2eaf6", weight=self.semi_weight, family=SEMI)
                cursor -= pitch
            cursor -= gap

    # =================================================================================
    # PAGE 2 - EXECUTIVE OVERVIEW
    # =================================================================================
    def page2(self):
        d = self.filt()
        k = self.kp(d)
        yy = self.yoy()
        X0, CW, G = self.X0, self.CW, self.GAP
        # ---- KPI row
        kw = (CW - 4 * G) / 5
        ky, kh = .775, .125

        def dl(metric, good_up=True, pts=False):
            if yy is None:
                return "No prior-year data", MUTED
            return self.delta(yy["c"][metric], yy["p"][metric], good_up, pts, yy["lab"])
        fc = GREEN if k["fill"] >= 100 else RED
        s1, c1 = dl("demand")
        s2, c2 = dl("supply")
        s3, c3 = dl("fill", True, True)
        s4, c4 = dl("price", False)
        gp = k["gap"] / k["demand"] * 100
        kd = [("Total demand", f"{human(k['demand'])} t", TXT, s1, c1, DEM),
              ("Total supply", f"{human(k['supply'])} t", TXT, s2, c2, SUP),
              ("Supply coverage", f"{k['fill']:.1f}%", fc, s3, c3, fc),
              ("Avg price / kg", f"{k['price']:.2f}", PRC, s4, c4, PRC),
              ("Net supply gap", f"{k['gap']:+,.0f} t", fc, f"{'Shortage' if k['gap'] < 0 else 'Surplus'}: {abs(gp):.1f}% of demand", fc, fc)]
        for i, (lab, val, vc, sub, sc, ac) in enumerate(kd):
            self.kpi(X0 + i * (kw + G), ky, kw, kh, lab, val, vc, sub, sc, ac,
                     tip=lambda lab=lab, val=val, yy=yy: self.kpi_tip(lab, val, yy))

        # ---- Row 2: monthly demand vs supply  |  price trend
        ry, rh = .395, .368
        wa = .452
        self.chart_monthly_ds(X0, ry, wa, rh)
        self.chart_monthly_price(X0 + wa + G, ry, CW - wa - G, rh)

        # ---- Row 3
        by, bh = .030, .355
        w1, w2 = .285, .235
        self.chart_yoy(X0, by, w1, bh)
        self.chart_position(X0 + w1 + G, by, w2, bh, d, k)
        self.chart_insights(X0 + w1 + w2 + 2 * G, by, CW - w1 - w2 - 2 * G, bh, d, k, yy)

    def kpi_tip(self, lab, val, yy):
        rows = [(None, "Current view", val)]
        if yy:
            m = {"Total demand": "demand", "Total supply": "supply", "Supply coverage": "fill",
                 "Avg price / kg": "price", "Net supply gap": "gap"}[lab]
            c, p = yy["c"][m], yy["p"][m]
            f = (lambda v: "-" if np.isnan(v) else (f"{v:.1f}%" if m == "fill" else (f"{v:.2f}" if m == "price" else f"{v:+,.0f} t" if m == "gap" else f"{v:,.0f} t")))
            rows += [(DEM, f"{yy['cur']} {yy['lab'].split('(')[-1].rstrip(')') if '(' in yy['lab'] else ''}".strip(), f(c)),
                     (SUP, f"{yy['prev']} same window", f(p))]
        else:
            rows.append((None, "Prior year", "not available"))
        return lab, rows

    def chart_monthly_ds(self, x, y, w, h):
        self.card(x, y, w, h, "Monthly demand vs supply (tons)", "click a month to filter")
        d = self.filt(skip=("Year", "Month"))
        idx, g = self.monthly(d)
        ax = self.new_ax(self.inner(x, y, w, h))
        xs = np.arange(len(idx))
        dem, sup = g.demand.values, g.supply.values
        lo = np.nanmin([np.nanmin(dem), np.nanmin(sup)]) * .85
        hi = np.nanmax([np.nanmax(dem), np.nanmax(sup)]) * 1.08
        ax.set_xlim(-.6, len(idx) - .4)
        ax.set_ylim(lo, hi)
        self.shade_period(ax, idx, lo, hi)
        ax.fill_between(xs, dem, sup, where=sup >= dem, interpolate=True, color=GREEN, alpha=.25, lw=0, zorder=2)
        ax.fill_between(xs, dem, sup, where=sup < dem, interpolate=True, color=RED, alpha=.25, lw=0, zorder=2)
        part = {i for i, p in enumerate(idx) if p in self.D.partial_ym}
        self.plot_series(ax, xs, dem, DEM, part)
        self.plot_series(ax, xs, sup, SUP, part)
        ax.set_xticks(xs[::3])
        ax.set_xticklabels([idx[i].strftime("%b %y") for i in range(0, len(idx), 3)])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: human(v)))
        self.legend(x + w - .012, y + h - .052, [(DEM, "Demand"), (SUP, "Supply"), (RED, "Shortage"), (GREEN, "Surplus")])
        for i in part:
            self.txt(x + .014, y + .020, f"* hollow / dashed = partial month ({idx[i].strftime('%b %Y')}, data to {self.D.cut_label})",
                     6.8, AMBER, weight="normal")

        def tip(i, p):
            r = g.iloc[i]
            if np.isnan(r.n) or r.n == 0:
                return p.strftime("%B %Y"), [(None, "No records", None)]
            rows = self.std_rows(r)
            if p in self.D.partial_ym:
                rows.append((AMBER, "Note", "Partial month"))
            return p.strftime("%B %Y"), rows
        self.period_regions(ax, idx, tip)

    def chart_monthly_price(self, x, y, w, h):
        self.card(x, y, w, h, "Average price per kg - monthly", "click a month to filter")
        d = self.filt(skip=("Year", "Month"))
        idx, g = self.monthly(d)
        ax = self.new_ax(self.inner(x, y, w, h))
        xs = np.arange(len(idx))
        pr = g.price.values
        lo, hi = np.nanmin(pr) * .96, np.nanmax(pr) * 1.04
        ax.set_xlim(-.6, len(idx) - .4)
        ax.set_ylim(lo, hi)
        self.shade_period(ax, idx, lo, hi)
        ax.fill_between(xs, lo, pr, color=PRC, alpha=.10, lw=0, zorder=2)
        roll = pd.Series(pr).rolling(3, min_periods=2).mean().values
        ax.plot(xs, roll, color="white", lw=1.2, ls="--", alpha=.75, zorder=3)
        part = {i for i, p in enumerate(idx) if p in self.D.partial_ym}
        self.plot_series(ax, xs, pr, PRC, part)
        ax.set_xticks(xs[::4])
        ax.set_xticklabels([idx[i].strftime("%b %y") for i in range(0, len(idx), 4)])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
        self.legend(x + w - .012, y + h - .052, [(PRC, "Avg price"), ("#ffffff", "3-mo trend")])

        def tip(i, p):
            r = g.iloc[i]
            if np.isnan(r.n) or r.n == 0:
                return p.strftime("%B %Y"), [(None, "No records", None)]
            prev = pr[i - 1] if i > 0 else np.nan
            rows = [(PRC, "Avg price", f"{r.price:.2f} /kg"), (None, "3-month trend", f"{roll[i]:.2f}")]
            if not np.isnan(prev):
                rows.append((GREEN if r.price <= prev else RED, "vs prev. month", f"{(r.price - prev) / prev * 100:+.1f}%"))
            rows.append((None, "Records", f"{int(r.n)}"))
            return p.strftime("%B %Y"), rows
        self.period_regions(ax, idx, tip)

    def chart_yoy(self, x, y, w, h):
        lab = f"Year on year - same window (Jan 1 - {self.D.cut_label})"
        self.card(x, y, w, h, "Like-for-like by year", "click a year")
        self.txt(x + .012, y + h - .046, f"Jan 1 - {self.D.cut_label} of every year (incomplete period handled)", 6.8, MUTED, weight="normal")
        d = self.filt(skip=("Year",))
        d = d[d.MD <= self.D.md_cut]
        years = self.D.years
        g = self.agg(d, "Year").reindex(years)
        ax = self.new_ax(self.inner(x, y, w, h, t=.105))
        xs = np.arange(len(years))
        ax.set_xlim(-.6, len(years) - .4)
        ax.set_ylim(0, np.nanmax([g.demand.max(), g.supply.max()]) * 1.22)
        for j, (col, c) in enumerate([("demand", DEM), ("supply", SUP)]):
            for i, yr in enumerate(years):
                v = g[col].iloc[i]
                if np.isnan(v):
                    continue
                al = 1.0 if self.sel("Year", yr) else .28
                ax.bar(i + (j - .5) * .38, v, .34, color=c, alpha=al, zorder=3)
                ax.text(i + (j - .5) * .38, v * 1.01, human(v), ha="center", va="bottom", fontsize=self.fs(7.2), color=TXT, alpha=max(al, .5))
        ax.set_xticks(xs)
        ax.set_xticklabels([str(v) for v in years])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: human(v)))
        self.legend(x + w - .012, y + h - .075, [(DEM, "Demand"), (SUP, "Supply")])
        ylo, yhi = ax.get_ylim()
        for i, yr in enumerate(years):
            self.reg(self.dbox(ax, i - .5, ylo, i + .5, yhi), click=lambda yr=yr: self.select("Year", yr),
                     tip=lambda i=i, yr=yr: (f"{yr}  (Jan 1 - {self.D.cut_label})", self.std_rows(g.iloc[i])))

    def chart_position(self, x, y, w, h, d, k):
        self.card(x, y, w, h, "Market position", "share of records")
        sh = d.Short.mean() * 100
        # Larger donut: axes now fills almost the whole card and the pie fills the axes.
        ax = self.new_ax([x + .010, y + .092, w - .020, h - .150], grid=None)
        ax.pie([100 - sh, sh], colors=[GREEN, RED], startangle=90, counterclock=False,
               radius=1.0, wedgeprops=dict(width=.27, edgecolor=(0, 0, 0, 0)))
        ax.set_aspect("equal")
        ax.set_xlim(-1.03, 1.03)
        ax.set_ylim(-1.03, 1.03)
        pb = ax.get_position()
        cx, cy = (pb.x0 + pb.x1) / 2, (pb.y0 + pb.y1) / 2
        fc = GREEN if k["fill"] >= 100 else RED
        # centre text sits fully inside the (wide) hole of the ring
        self.txt(cx, cy + .016, f"{k['fill']:.1f}%", 20, fc, ha="center", z=9)
        self.txt(cx, cy - .030, "COVERAGE", 8.2, TXT, ha="center", z=9)
        self.oval(self.ax_ui, x + .030, y + .052, .0045, fc=RED, z=6)
        self.txt(x + .040, y + .052, f"Shortage records {sh:.0f}%", 8.4, TXT)
        self.oval(self.ax_ui, x + .030, y + .026, .0045, fc=GREEN, z=6)
        self.txt(x + .040, y + .026, f"Surplus records {100 - sh:.0f}%", 8.4, TXT)
        self.reg(self.axbox(ax), tip=lambda: ("Market position", [
            (RED, "Shortage records", f"{int(d.Short.sum()):,}  ({sh:.1f}%)"),
            (GREEN, "Surplus records", f"{int((~d.Short).sum()):,}  ({100 - sh:.1f}%)"),
            (None, "Shortage", "supply below demand that day"),
            (fc, "Overall coverage", f"{k['fill']:.1f}%")]))

    def chart_insights(self, x, y, w, h, d, k, yy):
        self.card(x, y, w, h, "Key insights", "auto-generated")
        lines = []
        if k["gap"] < 0:
            lines.append((RED, f"Supply covers {k['fill']:.1f}% of demand - a shortfall of {abs(k['gap']):,.0f} t in the selected view."))
        else:
            lines.append((GREEN, f"Supply covers {k['fill']:.1f}% of demand - a surplus of {k['gap']:,.0f} t in the selected view."))
        if yy and not np.isnan(yy["p"]["price"]) and yy["p"]["price"]:
            ch = (yy["c"]["price"] - yy["p"]["price"]) / yy["p"]["price"] * 100
            lines.append((RED if ch > 0 else GREEN, f"Average price is {abs(ch):.1f}% {'higher' if ch > 0 else 'lower'} than {yy['prev']} over the same window."))
        mm = d.groupby("Month_Number").Demand_Tons.mean()
        if len(mm):
            lines.append((DEM, f"Demand per record peaks in {MONTHS[int(mm.idxmax()) - 1]} ({mm.max():.0f} t) and is lowest in {MONTHS[int(mm.idxmin()) - 1]} ({mm.min():.0f} t)."))
        rg = self.agg(d, "Region")
        if len(rg):
            wr = rg.gap_pct.idxmin()
            lines.append((AMBER, f"{wr} has the weakest coverage ({rg.loc[wr, 'fill']:.1f}%) - first candidate for extra procurement."))
        yy_ = y + h - .066
        for col, t in lines:
            wr_ = textwrap.wrap(t, 41)[:3]
            self.oval(self.ax_ui, x + .016, yy_ - .003, .0035, fc=col, z=6)
            for j, ln in enumerate(wr_):
                self.txt(x + .027, yy_ - j * .0225, ln, 7.9, "#d5e0f0", weight="normal")
            yy_ -= len(wr_) * .0225 + .024

    # =================================================================================
    # PAGE 3 - REGIONAL
    # =================================================================================
    def page3(self):
        X0, CW, G = self.X0, self.CW, self.GAP
        self.entity_cards("Region", "Region", self.D.regions, REG_COL, .730, .172, "region")
        regs = self.D.regions
        base = self.filt(skip=("Region",))
        g = self.agg(base, "Region").reindex(regs)
        selr = lambda c: self.sel("Region", c)
        ry, rh = .385, .335
        w1, w2 = .300, .240
        w3 = CW - w1 - w2 - 2 * G
        self.grouped_bars(X0, ry, w1, rh, "Demand vs supply by region", regs,
                          [("Demand", g.demand.values, DEM), ("Supply", g.supply.values, SUP)], selr,
                          lambda c: self.select("Region", c), lambda c: (c, self.std_rows(g.loc[c])), human)
        gp = g.gap_pct.values
        self.hbar_chart(X0 + w1 + G, ry, w2, rh, "Supply gap % by region", regs, gp,
                        [GREEN if v >= 0 else RED for v in gp], lambda c, v: f"{v:+.1f}%", selr,
                        lambda c: self.select("Region", c), lambda c: (c, self.std_rows(g.loc[c])), l=.06)
        avg = base.Price_per_kg.mean()
        pr = g.price.values
        self.hbar_chart(X0 + w1 + w2 + 2 * G, ry, w3, rh, "Average price per kg by region", regs, pr,
                        [REG_COL[r] for r in regs], lambda c, v: f"{v:.2f} ({(v / avg - 1) * 100:+.1f}%)", selr,
                        lambda c: self.select("Region", c), lambda c: (c, self.std_rows(g.loc[c])),
                        ref=avg, reflab=f"avg {avg:.2f}", l=.06)
        by, bh = .030, .345
        self.heatmap(X0, by, w1, bh)
        self.quarter_lines(X0 + w1 + G, by, w2, bh, "Quarterly supply coverage by region", "Region", "Region", regs, REG_COL,
                           "fill", 100, lambda v: f"{v:.1f}%")
        self.priority_table(X0 + w1 + w2 + 2 * G, by, w3, bh, g)

    def heatmap(self, x, y, w, h):
        self.card(x, y, w, h, "Supply coverage: region x rice", "click a cell")
        base = self.filt(skip=("Region", "Rice"))
        regs, rices = self.D.regions, self.D.rices
        gg = base.groupby(["Region", "Rice_Type"]).agg(dm=("Demand_Tons", "sum"), sp=("Supply_Tons", "sum"), n=("Rice_ID", "count"),
                                                        pr=("Price_per_kg", "mean"))
        M = np.full((len(regs), len(rices)), np.nan)
        for i, r in enumerate(regs):
            for j, c in enumerate(rices):
                if (r, c) in gg.index:
                    M[i, j] = gg.loc[(r, c), "sp"] / gg.loc[(r, c), "dm"] * 100
        ax = self.new_ax(self.inner(x, y, w, h, l=.06, r=.016, t=.09, b=.09), grid=None)
        cm = LinearSegmentedColormap.from_list("cov", [RED, "#f59e0b", GREEN])
        ax.imshow(M, cmap=cm, vmin=75, vmax=125, aspect="auto", alpha=.92)
        ax.set_xticks(range(len(rices)))
        ax.set_xticklabels(rices)
        ax.set_yticks(range(len(regs)))
        ax.set_yticklabels(regs)
        for s in ("left", "right", "top", "bottom"):
            ax.spines[s].set_visible(False)
        anysel = bool(self.f["Region"] or self.f["Rice"])
        for i, r in enumerate(regs):
            for j, c in enumerate(rices):
                if np.isnan(M[i, j]):
                    continue
                on = self.sel("Region", r) and self.sel("Rice", c)
                if anysel and not on:
                    ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fc="#050a16", alpha=.62, lw=0, zorder=3))
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fc="none", ec="#050a16", lw=2.5, zorder=4))
                ax.text(j, i, f"{M[i, j]:.0f}%", ha="center", va="center", fontsize=self.fs(10), color="#04101f", zorder=5)
                ax.text(j, i + .30, f"{int(gg.loc[(r, c), 'n'])} rec", ha="center", va="center", fontsize=self.fs(6), color="#04101f", zorder=5)
        ax.set_xlim(-.5, len(rices) - .5)
        ax.set_ylim(len(regs) - .5, -.5)
        self.txt(x + .012, y + .020, "red = shortage  |  amber ~ balanced  |  green = surplus (supply / demand)", 6.6, MUTED, weight="normal")
        for i, r in enumerate(regs):
            for j, c in enumerate(rices):
                if np.isnan(M[i, j]):
                    continue
                q = gg.loc[(r, c)]
                self.reg(self.dbox(ax, j - .5, i - .5, j + .5, i + .5), click=lambda r=r, c=c: self.pick_two("Region", r, "Rice", c),
                         tip=lambda r=r, c=c, q=q, v=M[i, j]: (f"{r}  x  {c}", [
                             (GREEN if v >= 100 else RED, "Coverage", f"{v:.1f}%"), (DEM, "Demand", f"{q.dm:,.0f} t"),
                             (SUP, "Supply", f"{q.sp:,.0f} t"), (PRC, "Avg price", f"{q.pr:.2f} /kg"), (None, "Records", f"{int(q.n)}")]))

    def quarter_lines(self, x, y, w, h, title, dim, col, values, cmap, metric, ref, fmt, ylab=None):
        self.card(x, y, w, h, title, "click a quarter")
        d = self.filt(skip=("Year", dim))
        qidx = pd.period_range(self.D.first.to_period("Q"), self.D.last.to_period("Q"), freq="Q")
        series = {}
        for v in values:
            sub = d[d[col] == v]
            series[v] = (self.agg(sub, "YQ").reindex(qidx)[metric].values if len(sub) else np.full(len(qidx), np.nan))
        allv = np.concatenate([s for s in series.values()])
        lo, hi = np.nanmin(allv), np.nanmax(allv)
        pad = (hi - lo) * .15 or 1
        ax = self.new_ax(self.inner(x, y, w, h))
        ax.set_xlim(-.6, len(qidx) - .4)
        ax.set_ylim(lo - pad, hi + pad)
        self.shade_period(ax, qidx, lo, hi, quarter=True)
        if ref is not None and lo - pad < ref < hi + pad:
            ax.axhline(ref, color="white", lw=1, ls="--", alpha=.55, zorder=2)
            ax.text(len(qidx) - .45, ref, " 100% = balanced", fontsize=self.fs(6.4), color=MUTED, va="bottom", ha="right")
        part = {i for i, p in enumerate(qidx) if p in self.D.partial_yq}
        for v in values:
            self.plot_series(ax, np.arange(len(qidx)), series[v], cmap[v], part, lw=1.9, alpha=1.0 if self.sel(dim, v) else .22, ms=2.8)
        ax.set_xticks(range(len(qidx)))
        ax.set_xticklabels([f"Q{p.quarter}\n{str(p.year)[2:]}" for p in qidx])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v_, _: f"{v_:.0f}" + ("%" if metric == "fill" else "")))
        self.legend(x + w - .012, y + h - .052, [(cmap[v], v) for v in values], 7)

        def tip(i, p):
            rows = [(cmap[v], v, fmt(series[v][i]) if not np.isnan(series[v][i]) else "-") for v in values]
            if p in self.D.partial_yq:
                rows.append((AMBER, "Note", f"Partial quarter (to {self.D.cut_label})"))
            return f"Q{p.quarter} {p.year}", rows
        self.period_regions(ax, qidx, tip, quarter=True)

    def priority_table(self, x, y, w, h, g):
        self.card(x, y, w, h, "Regions needing attention", "ranked by coverage")
        order = g.dropna(subset=["fill"]).sort_values("fill")
        heads = ["#", "REGION", "COVER", "SHORT", "ACTION"]
        cx = [x + .012, x + .030, x + w * .43, x + w * .60, x + w * .78]
        for hx, t in zip(cx, heads):
            self.txt(hx, y + h - .066, t, 6.6, MUTED)
        pitch, bh_ = .050, .042                      # tighter rows leave a clear strip for the footnote
        for i, (r, row) in enumerate(order.iterrows()):
            yy = y + h - .106 - i * pitch
            if row.fill < 90:
                lab, col = "URGENT", RED
            elif row.fill < 100:
                lab, col = "WATCH", AMBER
            else:
                lab, col = "STABLE", GREEN
            self.rrect(self.ax_bg, x + .008, yy - bh_ / 2, w - .016, bh_, to_rgba(col, .07), ec=to_rgba(col, .30), lw=.8, rad=.006, z=4)
            self.txt(cx[0], yy, str(i + 1), 9, col)
            self.oval(self.ax_ui, cx[1] + .004, yy, .0042, fc=REG_COL[r], z=6)
            self.txt(cx[1] + .014, yy, r, 8.6)
            self.txt(cx[2], yy, f"{row.fill:.0f}%", 8.6, col)
            self.txt(cx[3], yy, f"{row.short * 100:.0f}%", 8.6, TXT)
            self.rrect(self.ax_bg, cx[4] - .004, yy - .012, w * .19, .024, to_rgba(col, .25), ec=to_rgba(col, .9), lw=.9, rad=.006, z=5)
            self.txt(cx[4] - .004 + w * .095, yy, lab, 6.6, col, ha="center")
            self.reg((x + .008, yy - bh_ / 2, x + w - .008, yy + bh_ / 2), click=lambda r=r: self.select("Region", r),
                     tip=lambda r=r, row=row: (r, self.std_rows(row) + [(AMBER, "Shortage records", f"{row.short * 100:.0f}% of days")]))
        self.txt(x + .012, y + .036, "COVER = supply / demand.  SHORT = share of records", 6.4, MUTED, weight="normal")
        self.txt(x + .012, y + .016, "with supply below demand.  URGENT < 90%, WATCH < 100%.", 6.4, MUTED, weight="normal")

    # =================================================================================
    # PAGE 4 - VARIETY & PRICING
    # =================================================================================
    def page4(self):
        X0, CW, G = self.X0, self.CW, self.GAP
        rices = self.D.rices
        self.entity_cards("Rice", "Rice_Type", rices, RICE_COL, .730, .172, "rice")
        base = self.filt(skip=("Rice",))
        g = self.agg(base, "Rice_Type").reindex(rices)
        sel = lambda c: self.sel("Rice", c)
        click = lambda c: self.select("Rice", c)
        tipf = lambda c: (c, self.std_rows(g.loc[c]) + [(AMBER, "Shortage records", f"{g.loc[c, 'short'] * 100:.0f}% of days")])
        ry, rh = .385, .335
        w1, w2 = .255, .290
        w3 = CW - w1 - w2 - 2 * G
        avg = base.Price_per_kg.mean()
        pr = g.price.values
        self.hbar_chart(X0, ry, w1, rh, "Average price per kg by variety", rices, pr, [RICE_COL[r] for r in rices],
                        lambda c, v: f"{v:.2f} ({(v / avg - 1) * 100:+.1f}%)", sel, click, tipf, ref=avg, reflab=f"avg {avg:.2f}", l=.075)
        self.grouped_bars(X0 + w1 + G, ry, w2, rh, "Demand vs supply by variety", rices,
                          [("Demand", g.demand.values, DEM), ("Supply", g.supply.values, SUP)], sel, click, tipf, human)
        ov = base.Short.mean() * 100
        sr = (g.short * 100).values
        self.hbar_chart(X0 + w1 + w2 + 2 * G, ry, w3, rh, "Shortage risk - % of records with supply < demand", rices, sr,
                        [RED if v > ov else AMBER for v in sr], lambda c, v: f"{v:.0f}%", sel, click, tipf,
                        ref=ov, reflab=f"avg {ov:.0f}%", l=.075)
        by, bh = .030, .345
        wq = .430
        self.quarter_lines(X0, by, wq, bh, "Price movement by variety - quarterly avg / kg", "Rice", "Rice_Type", rices, RICE_COL,
                           "price", None, lambda v: f"{v:.2f}")
        self.price_box(X0 + wq + G, by, CW - wq - G, bh)

    def price_box(self, x, y, w, h):
        self.card(x, y, w, h, "Price distribution by variety", "box = middle 50%")
        d = self.filt(skip=("Rice",))
        rices = self.D.rices
        stats = []
        for r in rices:
            v = d[d.Rice_Type == r].Price_per_kg.values
            if len(v) < 3:
                stats.append(None)
                continue
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            iqr = q3 - q1
            wl, wh = v[v >= q1 - 1.5 * iqr].min(), v[v <= q3 + 1.5 * iqr].max()
            stats.append(dict(q1=q1, med=med, q3=q3, whislo=wl, whishi=wh, n=len(v), mean=v.mean(), mn=v.min(), mx=v.max()))
        ok = [s for s in stats if s]
        if not ok:
            return
        lo, hi = min(s["whislo"] for s in ok), max(s["whishi"] for s in ok)
        pad = (hi - lo) * .12
        ax = self.new_ax(self.inner(x, y, w, h, b=.075))
        ax.set_xlim(-.6, len(rices) - .4)
        ax.set_ylim(lo - pad, hi + pad)
        for i, (r, s) in enumerate(zip(rices, stats)):
            if not s:
                continue
            al = 1.0 if self.sel("Rice", r) else .28
            c = RICE_COL[r]
            ax.plot([i, i], [s["whislo"], s["q1"]], color=c, lw=1.6, alpha=al, zorder=3)
            ax.plot([i, i], [s["q3"], s["whishi"]], color=c, lw=1.6, alpha=al, zorder=3)
            for e in (s["whislo"], s["whishi"]):
                ax.plot([i - .12, i + .12], [e, e], color=c, lw=1.6, alpha=al, zorder=3)
            ax.add_patch(Rectangle((i - .26, s["q1"]), .52, s["q3"] - s["q1"], fc=to_rgba(c, .30 * (al + .2)), ec=to_rgba(c, al), lw=1.6, zorder=4))
            ax.plot([i - .26, i + .26], [s["med"], s["med"]], color="white", lw=2.4, alpha=al, zorder=5)
            ax.plot(i, s["mean"], marker="D", ms=4.5, color="#04101f", mec="white", mew=1, alpha=al, zorder=6)
            ax.text(i + .30, s["med"], f"{s['med']:.1f}", fontsize=self.fs(7.4), color=TXT, va="center", alpha=max(al, .5))
        ax.set_xticks(range(len(rices)))
        ax.set_xticklabels(rices)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
        self.txt(x + .014, y + .018, "white line = median  |  diamond = mean  |  whiskers = 1.5 x IQR", 6.4, MUTED, weight="normal")
        ylo, yhi = ax.get_ylim()
        for i, (r, s) in enumerate(zip(rices, stats)):
            if not s:
                continue
            self.reg(self.dbox(ax, i - .5, ylo, i + .5, yhi), click=lambda r=r: self.select("Rice", r),
                     tip=lambda r=r, s=s: (r, [(RICE_COL[r], "Median", f"{s['med']:.2f}"), (None, "Mean", f"{s['mean']:.2f}"),
                                               (None, "Q1 - Q3", f"{s['q1']:.2f} - {s['q3']:.2f}"),
                                               (None, "Typical range", f"{s['whislo']:.2f} - {s['whishi']:.2f}"),
                                               (None, "Records", f"{s['n']}")]))

    # =================================================================================
    # PAGE 5 - TRADE & CLIMATE
    # =================================================================================
    def page5(self):
        X0, CW, G = self.X0, self.CW, self.GAP
        base = self.filt(skip=("Trade",))
        tr = self.D.trades
        gt = self.agg(base, "Import_Export").reindex(tr)
        kw = (CW - 4 * G) / 5
        ky, kh = .775, .125
        tot = max(int(gt.n.sum()), 1)
        for i, t in enumerate(tr):
            r = gt.loc[t]
            self.kpi(X0 + i * (kw + G), ky, kw, kh, f"{t} records", f"{int(r.n) if not np.isnan(r.n) else 0:,}", TXT,
                     f"{(0 if np.isnan(r.n) else r.n) / tot * 100:.1f}% of trade activity", MUTED, TRADE_COL[t],
                     click=lambda t=t: self.select("Trade", t), tip=lambda r=r, t=t: (f"{t} activity", self.std_rows(r)),
                     selected=t in self.f["Trade"])
        for i, t in enumerate(tr):
            r = gt.loc[t]
            self.kpi(X0 + (i + 2) * (kw + G), ky, kw, kh, f"Avg {t.lower()} price / kg", "-" if np.isnan(r.price) else f"{r.price:.2f}", PRC,
                     f"{t} records only", MUTED, TRADE_COL[t], tip=lambda r=r, t=t: (f"{t} price", self.std_rows(r)))
        if len(tr) == 2 and not np.isnan(gt.price).any():
            pg = (gt.loc["Import", "price"] - gt.loc["Export", "price"]) / gt.loc["Export", "price"] * 100
            col = RED if pg > 0 else GREEN
            self.kpi(X0 + 4 * (kw + G), ky, kw, kh, "Import vs export price", f"{pg:+.1f}%", col,
                     "Imports cost more" if pg > 0 else "Imports cost less", col, AMBER,
                     tip=lambda: ("Import vs export price", [(TRADE_COL["Import"], "Import avg", f"{gt.loc['Import', 'price']:.2f} /kg"),
                                                             (TRADE_COL["Export"], "Export avg", f"{gt.loc['Export', 'price']:.2f} /kg"),
                                                             (col, "Difference", f"{pg:+.2f}%")]))
        else:
            self.kpi(X0 + 4 * (kw + G), ky, kw, kh, "Import vs export price", "-", MUTED, "Needs both trade types", MUTED, AMBER)

        ry, rh = .395, .368
        w1, w2 = .250, .300
        w3 = CW - w1 - w2 - 2 * G
        self.trade_by_region(X0, ry, w1, rh)
        self.trade_quarterly(X0 + w1 + G, ry, w2, rh)
        self.price_by_rice_trade(X0 + w1 + w2 + 2 * G, ry, w3, rh)
        by, bh = .030, .355
        w4 = .300
        d = self.filt()
        s1 = self.scatter(X0, by, w4, bh, d, "Rainfall_mm", "Demand_Tons", "Rainfall vs demand", "Rainfall (mm)", "Demand (tons / record)")
        s2 = self.scatter(X0 + w4 + G, by, w4, bh, d, "Temperature_C", "Supply_Tons", "Temperature vs supply", "Temperature (\u00B0C)", "Supply (tons / record)")
        self.climate_card(X0 + 2 * w4 + 2 * G, by, CW - 2 * w4 - 2 * G, bh, d, s1, s2)

    def trade_by_region(self, x, y, w, h):
        d = self.filt(skip=("Region", "Trade"))
        regs = self.D.regions
        g = d.groupby(["Region", "Import_Export"]).size().unstack(fill_value=0).reindex(regs).fillna(0)
        ser = [(t, g[t].values.astype(float) if t in g else np.zeros(len(regs)), TRADE_COL[t]) for t in self.D.trades]
        al = lambda c, lab: 1.0 if self.sel("Trade", lab) else .35

        def tip(c):
            rows = [(TRADE_COL[t], f"{t} records", f"{int(g.loc[c, t]) if t in g else 0}") for t in self.D.trades]
            rows.append((None, "Total", f"{int(g.loc[c].sum())}"))
            sub = d[d.Region == c]
            for t in self.D.trades:
                s2 = sub[sub.Import_Export == t]
                if len(s2):
                    rows.append((TRADE_COL[t], f"{t} avg price", f"{s2.Price_per_kg.mean():.2f}"))
            return c, rows
        self.grouped_bars(x, y, w, h, "Trade records by region", regs, ser, lambda c: self.sel("Region", c),
                          lambda c: self.select("Region", c), tip, lambda v: f"{v:.0f}", alphafn=al)

    def trade_quarterly(self, x, y, w, h):
        self.card(x, y, w, h, "Trade activity over time (records)", "click a quarter")
        d = self.filt(skip=("Year", "Trade"))
        qidx = pd.period_range(self.D.first.to_period("Q"), self.D.last.to_period("Q"), freq="Q")
        g = d.groupby(["YQ", "Import_Export"]).size().unstack(fill_value=0).reindex(qidx).fillna(0)
        ax = self.new_ax(self.inner(x, y, w, h))
        xs = np.arange(len(qidx))
        tot = g.sum(axis=1).values
        ax.set_xlim(-.6, len(qidx) - .4)
        ax.set_ylim(0, max(tot.max(), 1) * 1.2)
        self.shade_period(ax, qidx, 0, tot.max(), quarter=True)
        bottom = np.zeros(len(qidx))
        for t in self.D.trades:
            v = g[t].values if t in g else np.zeros(len(qidx))
            al = 1.0 if self.sel("Trade", t) else .3
            bars = ax.bar(xs, v, .62, bottom=bottom, color=TRADE_COL[t], alpha=al, zorder=3)
            for i, b in enumerate(bars):
                if qidx[i] in self.D.partial_yq:
                    b.set_hatch("///")
                    b.set_edgecolor((1, 1, 1, .7))
                    b.set_linewidth(0)
            bottom += v
        for i, t_ in enumerate(tot):
            ax.text(i, t_ + tot.max() * .02, f"{int(t_)}", ha="center", va="bottom", fontsize=self.fs(7), color=TXT)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"Q{p.quarter}\n{str(p.year)[2:]}" for p in qidx])
        self.legend(x + w - .012, y + h - .052, [(TRADE_COL[t], t) for t in self.D.trades])
        self.txt(x + .014, y + .018, "hatched = partial quarter (Q3 25 ends Sep 26)", 6.6, AMBER, weight="normal")

        def tip(i, p):
            sub = d[d.YQ == p]
            rows = [(TRADE_COL[t], f"{t} records", f"{int(g[t].iloc[i]) if t in g else 0}") for t in self.D.trades]
            rows.append((None, "Total", f"{int(tot[i])}"))
            for t in self.D.trades:
                s2 = sub[sub.Import_Export == t]
                if len(s2):
                    rows.append((TRADE_COL[t], f"{t} avg price", f"{s2.Price_per_kg.mean():.2f}"))
            if p in self.D.partial_yq:
                rows.append((AMBER, "Note", "Partial quarter"))
            return f"Q{p.quarter} {p.year}", rows
        self.period_regions(ax, qidx, tip, quarter=True)

    def price_by_rice_trade(self, x, y, w, h):
        d = self.filt(skip=("Rice", "Trade"))
        rices = self.D.rices
        g = d.groupby(["Rice_Type", "Import_Export"]).Price_per_kg.mean().unstack().reindex(rices)
        ser = [(t, g[t].values if t in g else np.full(len(rices), np.nan), TRADE_COL[t]) for t in self.D.trades]
        al = lambda c, lab: 1.0 if self.sel("Trade", lab) else .35

        def tip(c):
            rows = [(TRADE_COL[t], f"{t} avg", f"{g.loc[c, t]:.2f} /kg") for t in self.D.trades if t in g and not np.isnan(g.loc[c, t])]
            if len(rows) == 2:
                df_ = (g.loc[c, "Import"] - g.loc[c, "Export"]) / g.loc[c, "Export"] * 100
                rows.append((RED if df_ > 0 else GREEN, "Import vs export", f"{df_:+.1f}%"))
            return c, rows
        self.grouped_bars(x, y, w, h, "Avg price: import vs export", rices, ser, lambda c: self.sel("Rice", c),
                          lambda c: self.select("Rice", c), tip, lambda v: f"{v:.1f}", alphafn=al, ytop=1.28)

    def scatter(self, x, y, w, h, d, xc, yc, title, xl, yl):
        self.card(x, y, w, h, title, "dots = records, coloured by region")
        ax = self.new_ax(self.inner(x, y, w, h, l=.058, b=.105), grid="both")
        xv, yv = d[xc].values, d[yc].values
        for r in self.D.regions:
            m = (d.Region == r).values
            ax.scatter(xv[m], yv[m], s=13, color=REG_COL[r], alpha=.55, lw=0, zorder=3)
        res = dict(r=np.nan, slope=np.nan, n=len(d))
        xlo, xhi = xv.min(), xv.max()
        ylo_, yhi_ = yv.min(), yv.max()
        ax.set_xlim(xlo - (xhi - xlo) * .03, xhi + (xhi - xlo) * .03)
        ax.set_ylim(ylo_ - (yhi_ - ylo_) * .06, yhi_ + (yhi_ - ylo_) * .10)
        if len(d) > 3 and xv.std() > 0 and yv.std() > 0:
            r = np.corrcoef(xv, yv)[0, 1]
            sl, ic = np.polyfit(xv, yv, 1)
            gx = np.array([xlo, xhi])
            ax.plot(gx, sl * gx + ic, color="white", lw=2, ls="--", zorder=5)
            res.update(r=r, slope=sl)
            strength = self.strength(r)
            self.rrect(self.ax_bg, x + w - .115, y + h - .060, .104, .026, to_rgba(GREEN if abs(r) >= .3 else AMBER, .20),
                       ec=to_rgba(GREEN if abs(r) >= .3 else AMBER, .8), lw=.9, rad=.006, z=4)
            self.txt(x + w - .063, y + h - .047, f"r = {r:+.2f}  {strength}", 7, TXT, ha="center")
        ax.set_xlabel(xl, fontsize=self.fs(7.8), color=MUTED, labelpad=3)
        ax.set_ylabel(yl, fontsize=self.fs(7.8), color=MUTED, labelpad=3)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: human(v)))
        self.reg(self.axbox(ax), tip=lambda: (title, [
            (GREEN if abs(res["r"]) >= .3 else AMBER, "Correlation (r)", "-" if np.isnan(res["r"]) else f"{res['r']:+.3f}"),
            (None, "Strength", "-" if np.isnan(res["r"]) else self.strength(res["r"], long=True)),
            (None, "Trend", "-" if np.isnan(res["slope"]) else f"{res['slope'] * (10 if xc == 'Rainfall_mm' else 1):+.2f} t per {'10 mm' if xc == 'Rainfall_mm' else '1 \u00B0C'}"),
            (None, "Records", f"{res['n']:,}")]))
        return res

    @staticmethod
    def strength(r, long=False):
        a = abs(r)
        s = "negligible" if a < .1 else "weak" if a < .3 else "moderate" if a < .5 else "strong"
        if long and a >= .1:
            s += " positive" if r > 0 else " negative"
        return s

    def climate_card(self, x, y, w, h, d, s1, s2):
        self.card(x, y, w, h, "Climate signals", "correlation is not causation")
        items = []
        if len(d) > 8:
            q = d.Rainfall_mm.quantile([.25, .75])
            wet, dry = d[d.Rainfall_mm >= q.iloc[1]].Demand_Tons.mean(), d[d.Rainfall_mm <= q.iloc[0]].Demand_Tons.mean()
            q2 = d.Temperature_C.quantile([.25, .75])
            hot, cool = d[d.Temperature_C >= q2.iloc[1]].Supply_Tons.mean(), d[d.Temperature_C <= q2.iloc[0]].Supply_Tons.mean()
            items.append((DEM, f"Rain vs demand: r = {s1['r']:+.2f} ({self.strength(s1['r'])})",
                          f"Wettest 25% of days: demand {((wet / dry) - 1) * 100:+.1f}% vs driest 25%."))
            items.append((SUP, f"Temp vs supply: r = {s2['r']:+.2f} ({self.strength(s2['r'])})",
                          f"Hottest 25% of days: supply {((hot / cool) - 1) * 100:+.1f}% vs coolest 25%."))
            weak = max(abs(s1["r"]), abs(s2["r"])) < .3
            items.append((AMBER if weak else GREEN, "Reading",
                          "No strong climate link in this view - price and demand look driven by other factors."
                          if weak else "A noticeable climate pattern exists - investigate by region and variety."))
        yy = y + h - .070
        for col, head, body in items:
            self.oval(self.ax_ui, x + .014, yy, .0035, fc=col, z=6)
            self.txt(x + .024, yy, head, 7.4, TXT)
            for j, ln in enumerate(textwrap.wrap(body, 34)[:3]):
                self.txt(x + .024, yy - .026 - j * .0215, ln, 7.2, "#d5e0f0", weight="normal")
            yy -= .026 + len(textwrap.wrap(body, 34)[:3]) * .0215 + .034


# =====================================================================================
def main():
    csv = str(Path(sys.argv[1]).expanduser()) if len(sys.argv) > 1 and Path(sys.argv[1]).expanduser().is_file() else find_file(CSV_NAME)
    if not csv:
        sys.exit(f"Cannot find {CSV_NAME}. Put it next to this script or pass its path as an argument.")
    model = DataModel(csv)
    model.print_audit()
    dash = Dashboard(model)
    dash.export_pdf()
    plt.show()
    return dash


if __name__ == "__main__":
    main()
