from manim import *

class PercentagesLesson(Scene):
    def construct(self):

        # -------------------------
        # TITLE
        # -------------------------
        title = Text("Understanding Percentages")
        self.play(Write(title))
        self.wait(1)

        self.play(title.animate.to_edge(UP))

        # =========================
        # PART 1
        # WHAT DOES % MEAN?
        # =========================

        section = Text("Percent = Out of 100", font_size=36)
        section.next_to(title, DOWN)

        self.play(Write(section))

        grid = VGroup()

        for i in range(100):
            sq = Square(0.35)
            grid.add(sq)

        grid.arrange_in_grid(10, 10)
        grid.scale(0.8)
        grid.move_to(ORIGIN)

        self.play(Create(grid), run_time=2)

        fill_anims = []

        for i in range(25):
            fill_anims.append(
                grid[i].animate.set_fill(BLUE, opacity=1)
            )

        self.play(*fill_anims, run_time=2)

        equation = MathTex(
            r"25\% = \frac{25}{100}"
        ).scale(1.2)

        equation.next_to(grid, DOWN)

        self.play(Write(equation))

        self.wait(2)

        self.play(
            FadeOut(grid),
            FadeOut(equation),
            FadeOut(section)
        )

        # =========================
        # PART 2
        # FIND 30% OF 50
        # =========================

        section = Text(
            "Find 30% of 50",
            font_size=40
        )

        self.play(Write(section))

        self.wait()

        self.play(section.animate.to_edge(UP))

        bar = Rectangle(
            width=8,
            height=1
        )

        pieces = VGroup()

        for i in range(10):
            r = Rectangle(
                width=0.8,
                height=1
            )
            pieces.add(r)

        pieces.arrange(RIGHT, buff=0)
        pieces.move_to(ORIGIN)

        self.play(Create(pieces))

        total = Text("Total = 50")
        total.next_to(pieces, DOWN)

        self.play(Write(total))

        for i in range(3):
            self.play(
                pieces[i].animate.set_fill(
                    GREEN,
                    opacity=1
                ),
                run_time=0.3
            )

        step1 = MathTex(
            r"10\% = 5"
        )

        step2 = MathTex(
            r"30\% = 15"
        )

        step1.move_to(DOWN * 2)
        step2.move_to(DOWN * 2)

        self.play(Write(step1))
        self.wait()

        self.play(
            Transform(step1, step2)
        )

        formula = MathTex(
            r"0.30\times50=15"
        )

        formula.next_to(step1, DOWN)

        self.play(Write(formula))

        self.wait(2)

        self.play(
            FadeOut(pieces),
            FadeOut(total),
            FadeOut(step1),
            FadeOut(formula),
            FadeOut(section)
        )

        # =========================
        # PART 3
        # PERCENT INCREASE
        # =========================

        section = Text(
            "Increase 80 by 25%"
        )

        self.play(Write(section))
        self.play(section.animate.to_edge(UP))

        original = Rectangle(
            width=4,
            height=1,
            fill_opacity=1
        )

        add = Rectangle(
            width=1,
            height=1,
            fill_color=YELLOW,
            fill_opacity=1
        )

        add.next_to(
            original,
            RIGHT,
            buff=0
        )

        group = VGroup(
            original,
            add
        )

        self.play(Create(original))

        label = Text("80")
        label.move_to(original)

        self.play(Write(label))

        increase = MathTex(
            r"25\%\times80=20"
        )

        increase.to_edge(DOWN)

        self.play(Write(increase))

        self.play(
            GrowFromEdge(
                add,
                LEFT
            )
        )

        total_text = MathTex(
            r"80+20=100"
        )

        total_text.next_to(
            increase,
            DOWN
        )

        self.play(Write(total_text))

        self.wait(2)

        self.play(
            FadeOut(group),
            FadeOut(label),
            FadeOut(increase),
            FadeOut(total_text),
            FadeOut(section)
        )

        # =========================
        # PART 4
        # PERCENT DECREASE
        # =========================

        section = Text(
            "40% Off $50"
        )

        self.play(Write(section))
        self.play(section.animate.to_edge(UP))

        price = Text(
            "$50",
            font_size=80
        )

        self.play(Write(price))

        self.wait()

        discount = Text(
            "-40%",
            color=RED
        )

        discount.next_to(
            price,
            DOWN
        )

        self.play(Write(discount))

        result = Text(
            "$30",
            color=GREEN,
            font_size=90
        )

        self.play(
            Transform(
                price,
                result
            )
        )

        equation = MathTex(
            r"50-(0.4\times50)=30"
        )

        equation.to_edge(DOWN)

        self.play(Write(equation))

        self.wait(2)

        self.play(
            FadeOut(price),
            FadeOut(discount),
            FadeOut(equation),
            FadeOut(section)
        )

        # =========================
        # PART 5
        # SHORTCUTS
        # =========================

        section = Text(
            "Quick Tricks"
        )

        self.play(Write(section))

        tricks = VGroup(
            Text("10% → divide by 10"),
            Text("50% → divide by 2"),
            Text("25% → divide by 4"),
            Text("1% → divide by 100")
        )

        tricks.arrange(
            DOWN,
            aligned_edge=LEFT
        )

        tricks.next_to(
            section,
            DOWN
        )

        for t in tricks:
            self.play(
                Write(t)
            )

        self.wait(3)

        final = Text(
            "Percentages Complete!",
            font_size=48
        )

        self.play(
            FadeOut(tricks),
            Transform(
                section,
                final
            )
        )

        self.wait(3)
