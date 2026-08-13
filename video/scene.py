"""Manim scene: a narrated story of what a digital twin is, using the real code
and real results from this repo. Timed beat-by-beat to durations.json.

Render:
    manim -qm --fps 30 video/scene.py DigitalTwinStory
Then mux with the concatenated narration (see build_video.py).
"""

from __future__ import annotations

import json
import os

import numpy as np
from manim import *

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "durations.json")) as f:
    DURS = [s["dur"] for s in json.load(f)["segments"]]
with open(os.path.join(HERE, "assets", "data.json")) as f:
    DATA = json.load(f)

# palette
BG = "#0e1512"
INK = "#e7ebe8"
MUT = "#9aa5a0"
TEAL = "#4fbfa8"
AMBER = "#e0a848"
RED = "#e0736a"
SLATE = "#78b6c3"
GREY = "#9aa5a0"

config.background_color = BG


class DigitalTwinStory(Scene):
    def construct(self):
        beats = [
            self.beat_intro,     # 0
            self.beat_useful,    # 1
            self.beat_dials,     # 2
            self.beat_example,   # 3
            self.beat_code,      # 4
            self.beat_adaptive,  # 5
            self.beat_agent,     # 6
            self.beat_results,   # 7
            self.beat_close,     # 8
        ]
        for i, fn in enumerate(beats):
            dur = DURS[i] if i < len(DURS) else 6.0
            if i > 0 and self.mobjects:
                self.play(FadeOut(*self.mobjects), run_time=0.4)
                dur -= 0.4
            fn(dur)

    # ---- helpers --------------------------------------------------------
    def hold(self, used: float, dur: float):
        self.wait(max(0.2, dur - used))

    def label(self, txt, **kw):
        kw.setdefault("font_size", 30)
        kw.setdefault("color", INK)
        return Text(txt, **kw)

    # ---- beat 0: what is a digital twin --------------------------------
    def beat_intro(self, dur):
        title = Text("DIGITAL TWIN", weight=BOLD, font_size=54, color=INK).to_edge(UP, buff=0.7)
        sub = Text("a living model of a real thing", font_size=26, color=MUT).next_to(title, DOWN, buff=0.2)

        real = self._panel("REAL WORLD", TEAL, icon="block").shift(LEFT * 3.6 + DOWN * 0.3)
        twin = self._panel("TWIN  (live model)", SLATE, dashed=True, icon="grid").shift(RIGHT * 3.6 + DOWN * 0.3)

        arrow = Arrow(real.get_right(), twin.get_left(), buff=0.25, color=AMBER, stroke_width=5)
        alab = Text("sensor data", font_size=22, color=AMBER).next_to(arrow, UP, buff=0.12)

        t = 0
        self.play(Write(title), run_time=1.0); t += 1.0
        self.play(FadeIn(sub, shift=UP * 0.2), run_time=0.6); t += 0.6
        self.play(FadeIn(real, shift=RIGHT * 0.3), FadeIn(twin, shift=LEFT * 0.3), run_time=1.0); t += 1.0
        self.play(GrowArrow(arrow), FadeIn(alab), run_time=0.8); t += 0.8
        # stream data dots along the arrow to fill remaining time with life
        t += self._flow(arrow.get_start(), arrow.get_end(), AMBER, dur - t)
        self.hold(t, dur)

    # ---- beat 1: why it's useful ---------------------------------------
    def beat_useful(self, dur):
        real = self._panel("REAL WORLD", TEAL, icon="block").shift(LEFT * 3.6)
        twin = self._panel("TWIN  (live model)", SLATE, dashed=True, icon="grid").shift(RIGHT * 3.6)
        up = Arrow(real.get_right(), twin.get_left(), buff=0.25, color=AMBER, stroke_width=5).shift(UP * 0.35)
        dn = Arrow(twin.get_left(), real.get_right(), buff=0.25, color=TEAL, stroke_width=5).shift(DOWN * 0.35)
        ulab = Text("sensor data", font_size=20, color=AMBER).next_to(up, UP, buff=0.1)
        dlab = Text("actions  &  predictions", font_size=20, color=TEAL).next_to(dn, DOWN, buff=0.1)
        q = Text('"What happens next?   What should I do?"', font_size=30, color=INK).to_edge(DOWN, buff=0.9)

        t = 0
        self.play(FadeIn(real), FadeIn(twin), run_time=0.6); t += 0.6
        self.play(GrowArrow(up), FadeIn(ulab), run_time=0.7); t += 0.7
        self.play(GrowArrow(dn), FadeIn(dlab), run_time=0.7); t += 0.7
        self.play(Write(q), run_time=1.2); t += 1.2
        self.hold(t, dur)

    # ---- beat 2: three dials -------------------------------------------
    def beat_dials(self, dur):
        title = Text("Three dials", font_size=40, color=INK, weight=BOLD).to_edge(UP, buff=0.8)
        rows = [
            ("1", "Agency", "who makes the decisions", TEAL),
            ("2", "Coupling", "how tightly it grips the real system", AMBER),
            ("3", "Model evolution", "can it rewrite itself to match reality", SLATE),
        ]
        cards = VGroup()
        for num, name, desc, col in rows:
            n = Text(num, font_size=40, color=col, weight=BOLD)
            nm = Text(name, font_size=30, color=INK, weight=BOLD)
            ds = Text(desc, font_size=24, color=MUT)
            txt = VGroup(nm, ds).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
            row = VGroup(n, txt).arrange(RIGHT, buff=0.5, aligned_edge=UP)
            bar = Line(UP * 0.5, DOWN * 0.5, color=col, stroke_width=6).next_to(row, LEFT, buff=0.3)
            cards.add(VGroup(bar, row))
        cards.arrange(DOWN, aligned_edge=LEFT, buff=0.55).next_to(title, DOWN, buff=0.6)

        t = 0
        self.play(Write(title), run_time=0.8); t += 0.8
        for c in cards:
            self.play(FadeIn(c, shift=RIGHT * 0.4), run_time=0.8); t += 0.8
        self.hold(t, dur)

    # ---- beat 3: concrete curing example -------------------------------
    def beat_example(self, dur):
        title = Text("Example: curing concrete", font_size=38, color=INK, weight=BOLD).to_edge(UP, buff=0.7)
        block = Square(1.8, fill_color="#6b6f6b", fill_opacity=1, stroke_color=MUT).shift(LEFT * 3.5 + DOWN * 0.3)
        blab = Text("fresh pour", font_size=22, color=MUT).next_to(block, DOWN, buff=0.2)

        # mini thermometer band
        ax = NumberLine(x_range=[0, 80, 20], length=5, color=MUT).shift(RIGHT * 2.2 + DOWN * 0.3)
        band = Rectangle(width=ax.n2p(50)[0] - ax.n2p(20)[0], height=0.5,
                         fill_color=TEAL, fill_opacity=0.25, stroke_width=0)
        band.move_to([(ax.n2p(20)[0] + ax.n2p(50)[0]) / 2, ax.get_center()[1], 0])
        bandlab = Text("safe band", font_size=20, color=TEAL).next_to(band, UP, buff=0.15)
        hot = Text("too hot -> cracks", font_size=20, color=RED).next_to(ax, DOWN, buff=0.35).align_to(ax, RIGHT)
        cold = Text("too cold -> weak", font_size=20, color=SLATE).next_to(ax, DOWN, buff=0.35).align_to(ax, LEFT)

        t = 0
        self.play(Write(title), run_time=0.8); t += 0.8
        self.play(FadeIn(block), FadeIn(blab), run_time=0.8); t += 0.8
        # heat shimmer: block reddens
        self.play(block.animate.set_fill("#b45a4a"), run_time=1.2); t += 1.2
        self.play(Create(ax), FadeIn(band), FadeIn(bandlab), run_time=1.0); t += 1.0
        self.play(FadeIn(cold, shift=UP * 0.2), FadeIn(hot, shift=UP * 0.2), run_time=0.8); t += 0.8
        self.hold(t, dur)

    # ---- beat 4: the real code -----------------------------------------
    def beat_code(self, dur):
        title = Text("The twin is a physics model", font_size=34, color=INK, weight=BOLD).to_edge(UP, buff=0.6)
        code = Code(
            code_string=DATA["code"],
            language="python",
            background="window",
            formatter_style="monokai",
            add_line_numbers=False,
        )
        if code.width > 11.0:
            code.scale_to_fit_width(11.0)
        code.next_to(title, DOWN, buff=0.4)

        t = 0
        self.play(Write(title), run_time=0.8); t += 0.8
        self.play(FadeIn(code, shift=UP * 0.3), run_time=1.6); t += 1.6
        # pulse the two key lines conceptually via a surrounding box
        box = SurroundingRectangle(code, color=TEAL, buff=0.12, stroke_width=2)
        self.play(Create(box), run_time=1.0); t += 1.0
        self.hold(t, dur)

    # ---- beat 5: adaptive calibration ----------------------------------
    def beat_adaptive(self, dur):
        c = DATA["calib"]
        title = Text("The twin tunes itself to real logs", font_size=34, color=INK, weight=BOLD).to_edge(UP, buff=0.6)
        ax = Axes(x_range=[0, 144, 36], y_range=[0, 60, 20], x_length=9.5, y_length=4.3,
                  axis_config={"color": MUT}).shift(DOWN * 0.4)
        xlab = Text("time ->", font_size=20, color=MUT).next_to(ax.x_axis, DOWN, buff=0.15)
        ylab = Text("temp (C)", font_size=20, color=MUT).next_to(ax.y_axis, UP, buff=0.1)

        measured = ax.plot_line_graph(c["hours"], c["measured"], line_color=INK,
                                      add_vertex_dots=True, vertex_dot_radius=0.035,
                                      stroke_width=0)
        guess = ax.plot_line_graph(c["hours"], c["guess"], line_color=RED, add_vertex_dots=False)
        fit = ax.plot_line_graph(c["hours"], c["fit"], line_color=TEAL, add_vertex_dots=False)

        rmse = Text(f"error: {c['rmse_before']:.0f} C off", font_size=28, color=RED).to_corner(UR, buff=0.8).shift(DOWN*0.2)
        legend = VGroup(
            self._key(INK, "measured (sensors)"),
            self._key(RED, "generic guess"),
            self._key(TEAL, "fitted twin"),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).to_corner(UL, buff=0.9).shift(DOWN * 0.9)

        t = 0
        self.play(Write(title), run_time=0.8); t += 0.8
        self.play(Create(ax), FadeIn(xlab), FadeIn(ylab), run_time=1.0); t += 1.0
        self.play(FadeIn(measured), FadeIn(legend), run_time=1.0); t += 1.0
        self.play(Create(guess), FadeIn(rmse), run_time=1.2); t += 1.2
        rmse2 = Text(f"error: {c['rmse_after']:.2f} C off", font_size=28, color=TEAL).move_to(rmse)
        self.play(Transform(guess, fit), Transform(rmse, rmse2), run_time=2.2); t += 2.2
        self.hold(t, dur)

    # ---- beat 6: agent in the loop -------------------------------------
    def beat_agent(self, dur):
        twin = self._box("TWIN", SLATE).shift(LEFT * 3.0)
        agent = self._box("AGENT", TEAL).shift(RIGHT * 3.0)
        a1 = Arrow(twin.get_top(), agent.get_top(), path_arc=-1.1, color=SLATE, stroke_width=5,
                   buff=0.2)
        a2 = Arrow(agent.get_bottom(), twin.get_bottom(), path_arc=-1.1, color=TEAL, stroke_width=5,
                   buff=0.2)
        l1 = Text("state", font_size=22, color=SLATE).next_to(a1, UP, buff=0.1)
        l2 = Text("heat / cool", font_size=22, color=TEAL).next_to(a2, DOWN, buff=0.1)
        cap = Text("every hour: observe -> decide -> act", font_size=26, color=MUT).to_edge(DOWN, buff=0.9)

        t = 0
        self.play(FadeIn(twin), FadeIn(agent), run_time=0.8); t += 0.8
        self.play(GrowArrow(a1), FadeIn(l1), run_time=0.7); t += 0.7
        self.play(GrowArrow(a2), FadeIn(l2), run_time=0.7); t += 0.7
        self.play(Write(cap), run_time=1.0); t += 1.0
        # pulse the loop
        while dur - t > 1.2:
            self.play(Indicate(a1, color=INK, scale_factor=1.1), run_time=0.6)
            self.play(Indicate(a2, color=INK, scale_factor=1.1), run_time=0.6)
            t += 1.2
        self.hold(t, dur)

    # ---- beat 7: results ------------------------------------------------
    def beat_results(self, dur):
        r = DATA["results"]
        title = Text("Same pour, three controllers", font_size=34, color=INK, weight=BOLD).to_edge(UP, buff=0.5)
        ax = Axes(x_range=[0, 120, 30], y_range=[0, 85, 20], x_length=10.5, y_length=4.6,
                  axis_config={"color": MUT}).shift(DOWN * 0.5)
        xlab = Text("hours since pour", font_size=20, color=MUT).next_to(ax.x_axis, DOWN, buff=0.12)
        ylab = Text("temp (C)", font_size=20, color=MUT).next_to(ax.y_axis, UP, buff=0.1)

        yt = VGroup(*[Text(str(v), font_size=16, color=MUT).next_to(ax.c2p(0, v), LEFT, buff=0.12)
                      for v in (20, 50, 80)])
        band = self._band_rect(ax, r["band"][0], r["band"][1], TEAL)
        hi = DashedLine(ax.c2p(0, r["hard"][1]), ax.c2p(120, r["hard"][1]), color=RED, stroke_width=2)
        hilab = Text("65 C = damage", font_size=18, color=RED).next_to(hi, UP, buff=0.05).align_to(ax, RIGHT)

        nc = ax.plot_line_graph(r["hours"], r["no_control"], line_color=GREY, add_vertex_dots=False)
        bb = ax.plot_line_graph(r["hours"], r["bang_bang"], line_color=AMBER, add_vertex_dots=False)
        pp = ax.plot_line_graph(r["hours"], r["ppo"], line_color=TEAL, add_vertex_dots=False)

        m = r["metrics"]
        leg = VGroup(
            self._key(GREY, f"no control  -  peak {m['no_control']['peak']:.0f} C, cracks"),
            self._key(AMBER, f"thermostat  -  {m['bang_bang']['in_band']:.0f}% in band"),
            self._key(TEAL, f"learned agent  -  {m['ppo']['in_band']:.0f}% in band"),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).scale(0.8).to_corner(DL, buff=0.7).shift(UP*0.1)

        t = 0
        self.play(Write(title), run_time=0.7); t += 0.7
        self.play(Create(ax), FadeIn(xlab), FadeIn(ylab), FadeIn(yt), FadeIn(band), run_time=1.0); t += 1.0
        self.play(Create(hi), FadeIn(hilab), run_time=0.6); t += 0.6
        self.play(Create(nc), run_time=2.2); t += 2.2
        crack = Text("CRACK!", font_size=30, color=RED, weight=BOLD).move_to(ax.c2p(45, 78))
        self.play(FadeIn(crack, scale=1.4), Flash(ax.c2p(38, 66), color=RED, line_length=0.3), run_time=0.8); t += 0.8
        self.play(Create(bb), FadeIn(leg[0]), FadeIn(leg[1]), run_time=2.2); t += 2.2
        self.play(Create(pp), FadeIn(leg[2]), run_time=2.2); t += 2.2
        self.hold(t, dur)

    # ---- beat 8: close --------------------------------------------------
    def beat_close(self, dur):
        line1 = Text("A digital twin", font_size=48, color=INK, weight=BOLD)
        line2 = Text("mirrors reality  -  adapts to it  -  acts on it", font_size=30, color=TEAL)
        grp = VGroup(line1, line2).arrange(DOWN, buff=0.4)
        repo = Text(DATA["repo"], font_size=24, color=MUT).to_edge(DOWN, buff=0.9)

        t = 0
        self.play(Write(line1), run_time=1.0); t += 1.0
        self.play(FadeIn(line2, shift=UP * 0.2), run_time=1.0); t += 1.0
        self.play(FadeIn(repo), run_time=0.8); t += 0.8
        self.hold(t, dur)

    # ==== small builders =================================================
    def _panel(self, name, color, dashed=False, icon=None):
        rect = RoundedRectangle(width=3.0, height=2.2, corner_radius=0.15,
                                stroke_color=color, stroke_width=3,
                                fill_color=color, fill_opacity=0.06)
        if dashed:
            rect = DashedVMobject(rect, num_dashes=40)
        lab = Text(name, font_size=22, color=color).next_to(rect.get_top(), DOWN, buff=0.2)
        art = self._icon(icon, color)
        if art is not None:
            art.move_to(rect.get_center() + DOWN * 0.15)
        return VGroup(rect, lab, art) if art is not None else VGroup(rect, lab)

    def _icon(self, kind, color):
        if kind == "block":
            return Square(0.9, fill_color="#6b6f6b", fill_opacity=1, stroke_color=MUT)
        if kind == "grid":
            g = VGroup(*[Square(0.28, stroke_color=color, stroke_width=2, fill_opacity=0)
                         for _ in range(9)])
            g.arrange_in_grid(3, 3, buff=0.05)
            return g
        return None

    def _box(self, name, color):
        rect = RoundedRectangle(width=2.4, height=1.4, corner_radius=0.15,
                                stroke_color=color, stroke_width=3,
                                fill_color=color, fill_opacity=0.08)
        lab = Text(name, font_size=28, color=color, weight=BOLD).move_to(rect)
        return VGroup(rect, lab)

    def _key(self, color, txt):
        dot = Dot(color=color, radius=0.09)
        t = Text(txt, font_size=22, color=INK)
        return VGroup(dot, t).arrange(RIGHT, buff=0.2)

    def _band_rect(self, ax, lo, hi, color):
        p_lo, p_hi = ax.c2p(0, lo), ax.c2p(120, hi)
        rect = Rectangle(width=p_hi[0] - p_lo[0], height=p_hi[1] - p_lo[1],
                         fill_color=color, fill_opacity=0.12, stroke_width=0)
        rect.move_to([(p_lo[0] + p_hi[0]) / 2, (p_lo[1] + p_hi[1]) / 2, 0])
        return rect

    def _flow(self, start, end, color, seconds):
        seconds = max(0.0, seconds)
        if seconds < 0.6:
            if seconds > 0:
                self.wait(seconds)
            return seconds
        line = Line(start, end)
        used = 0.0
        while seconds - used > 0.9:
            dots = VGroup(*[Dot(color=color, radius=0.06) for _ in range(3)])
            for k, d in enumerate(dots):
                d.move_to(line.point_from_proportion(0.0))
            self.play(
                LaggedStart(*[MoveAlongPath(d, line) for d in dots], lag_ratio=0.3),
                run_time=0.9, rate_func=linear,
            )
            self.remove(dots)
            used += 0.9
        return used
