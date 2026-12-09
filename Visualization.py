from manim import *
from manim_slides import Slide
import numpy as np
import os

class Title(Slide):
    def construct(self) -> None:
        title = Text("Automatic Differentiation", font_size=70)
        authors = Text("Tamás Klement, Marcell Pap", font_size=40)

        logo = ManimBanner().scale(0.2)
        t1, t2 = Text("Made with", font_size=20), Text("Manim", font_size=30)
        logo_text = VGroup(t1, t2).arrange(DOWN, buff=0.1)

        VGroup(logo, logo_text).arrange(RIGHT, buff=0.3).to_corner(DL, buff=0.5)
        VGroup(title, authors).arrange(DOWN, buff=0.8)

        self.next_slide
        self.play(LaggedStart(Write(title), Write(authors), lag_ratio=0.6))
        self.wait(2)
        self.play(LaggedStart(Write(t1), Write(t2), lag_ratio=0.6), DrawBorderThenFill(logo))

class EndCard(Slide):
    def construct(self):
        title = Text("Bibliography").to_edge(UP, buff=0.4)
        line = Line().set_length(13).move_to(title.get_bottom()).shift(DOWN*0.1)
        sources = [r"MIT OpenCourseWare. 2023. Lecture 5 Part 2: Forward Automatic Differentiation via Dual Numbers. YouTube. Video. https://www.youtube.com/watch?v=5F6roh4pmJU.",
                    r"Park, Seon Ki, and Milija Zupanski. 2022. 'Automatic Differentiation.' In Principles of Data Assimilation. Cambridge University Press. https://doi.org/10.1017/9781108924238.",
                    r"PyTorch. 2023a. 'A Gentle Introduction to Torch.Autograd.' Pytorch.Org. https://docs.pytorch.org/tutorials/beginner/blitz/autograd\_tutorial.html.",
                    r"PyTorch. 2023b. 'The Fundamentals of Autograd.' Pytorch.Org. https://docs.pytorch.org/tutorials/beginner/introyt/autogradyt\_tutorial.html.",
                    r"Seff, Ari. 2020. What Is Automatic Differentiation? YouTube. Video. https://www.youtube.com/watch?v=wG\_nF1awSSY."]

        bib = BulletedList(*[r"\begin{minipage}{16cm}" + source + r"\end{minipage}" for source in sources],
            font_size=20, buff=0.3).next_to(title.get_bottom(), DOWN, buff=0.5)
        thankyou = Text("Thank you for your attention!").to_edge(DOWN, buff=1.5)

        logo = ManimBanner().scale(0.15)
        t1, t2 = Text("Made with", font_size=15), Text("Manim", font_size=22)
        logo_text = VGroup(t1, t2).arrange(DOWN, buff=0.1)
        VGroup(logo, logo_text).arrange(RIGHT, buff=0.3).to_corner(DL, buff=0.4)

        self.play(Write(title), Create(line))
        self.play(LaggedStart(*[FadeIn(source, shift=RIGHT*0.2) for source in bib], lag_ratio=0.4))
        self.play(Write(thankyou))
        self.wait()
        self.play(LaggedStart(Write(t1), Write(t2), lag_ratio=0.6), DrawBorderThenFill(logo))

class Numerical(Slide):
    def construct(self):
        self.play(Write(Text("Recap: Numerical Differentiation", font_size=40).to_corner(UL, buff=0.5).shift(UP*0.15)))

        h = ValueTracker(0.1)
        f = lambda x : np.sin(0.25*x**3)
        df = lambda x : (f(x+h.get_value()) - f(x)) / h.get_value()
        x_0 = 2

        f_prime = lambda x : np.cos(0.25*x**3)*0.75*x**2
        fc = lambda f, x, h : (f(x+h)-f(x-h))/(2*h)

        equation = MathTex(r"f(x)=\sin \frac{x^3}4", font_size=DEFAULT_FONT_SIZE*1.2).to_edge(UP, buff=1.6)
        derivative = MathTex(r"f'(x)=\lim_{h\to0}\frac{f(x+h)-f(x)}{h}", font_size=DEFAULT_FONT_SIZE*1.2)

        approx_eq = MathTex(rf"\approx\frac{{f(2+{h.get_value():.4f})-f(2)}}{{{h.get_value():.4f}}}={df(2):.6f}", font_size=DEFAULT_FONT_SIZE*1.2).to_edge(DOWN, buff=1.3)
        approx = always_redraw(lambda: MathTex(rf"\approx\frac{{f(2+{h.get_value():.4f})-f(2)}}{{{h.get_value():.4f}}}={df(2):.6f}", font_size=DEFAULT_FONT_SIZE*1.2).to_edge(DOWN, buff=1.3))

        self.play(Write(equation))
        self.wait()

        self.play(Write(derivative))
        self.wait()
        
        self.play(Transform(derivative, MathTex(r"f'(2)=\lim_{h\to0}\frac{f(2+h)-f(2)}{h}", font_size=DEFAULT_FONT_SIZE*1.2)))
        self.wait()

        self.play(Write(approx_eq))
        self.wait()

        self.remove(approx_eq)
        self.add(approx)

        self.play(h.animate.set_value(0.0001), run_time=2.5, rate_func=rate_functions.ease_out_quart)
        self.next_slide()

        error_eq = MathTex(r"\epsilon=\left|f'(x)-\frac{f(x+h)-f(x-h)}{2h}\right|", font_size=DEFAULT_FONT_SIZE*0.7).shift(UP*1.3).shift(LEFT*0.1)
        self.play(LaggedStart(FadeOut(derivative), FadeOut(approx)))
        self.play(LaggedStart(Transform(equation, equation.copy().scale(0.6).next_to(error_eq, UP, buff=0.4)), GrowFromCenter(error_eq)))

        h_vals = np.logspace(-3, -10, num=10)
        epsilon = abs(fc(f, x_0, h_vals) - f_prime(x_0))

        ax = Axes(
            x_range=[-10.5, -2.5, 1],
            y_range=[-12, -5, 1],
            axis_config=dict(scaling=LogBase(), include_numbers=True, font_size=25),
            x_length=10,
            y_length=5
        ).to_edge(LEFT, buff=0.8)
        graph = ax.plot_line_graph(h_vals, epsilon, line_color=RED_D, vertex_dot_radius=0)
        labels = ax.get_axis_labels(
            Tex("h").scale(1), MathTex(r"\epsilon").scale(1)
        )
        self.play(LaggedStart(Create(ax, run_time=2), Create(graph, run_time=2), Write(labels), lag_ratio=0.5), run_time=3)
        self.wait(1)

        e1 = Text("Truncation error", color=GREEN_D, font_size=30).shift(DOWN+3.5*RIGHT)
        e2 = Text("Rounding error", color=BLUE_E, font_size=30).shift(DOWN+3.7*LEFT)
        self.play(Succession(Write(e1), Write(e2)))

class NumericalIssues(Slide):
    def construct(self):
        t1 = Text("Finite Differences", font_size=50)
        symlist = VGroup()
        marks = [True, False, False, False]
        texts = ["Simple", "Approximation", "Optimal h unclear", "Separate call for\neach parameter"]
        for m, t in zip(marks, texts):
            mark = Tex(r"\checkmark", font_size=60, color=GREEN) if m else Cross(scale_factor=0.2)
            row = VGroup(mark, Text(t, font_size=40)).arrange(RIGHT, buff=0.3)
            symlist.add(row)
        symlist.arrange(DOWN, buff=0.6, aligned_edge=LEFT)
        VGroup(t1, symlist).arrange(DOWN, buff=1)

        self.play(LaggedStart(AddTextLetterByLetter(t1, run_time=1.5), *[FadeIn(row, shift=RIGHT*0.3) for row in symlist], lag_ratio=0.8))

class Symbolic(Slide):
    def construct(self) -> None:
        self.play(FadeIn(Text(" Symbolic Differentiation", font_size=40).to_corner(UL, buff=0.5)))
        eq = MathTex(r"F(x)=f(g(h(x)))", font_size=DEFAULT_FONT_SIZE*1.2)
        deq = MathTex(r"\frac{dF}{dx}=\frac{df}{dg}\cdot\frac{dg}{dh}\cdot\frac{dh}{dx}")
        equations = VGroup(eq, deq).arrange(DOWN, buff=1.5)

        implementation = Code(
            os.path.join("code_snippets","Symbolic_implementation.py"),
            language="python",
            background="window",
            background_config={"stroke_color": "maroon"},
            paragraph_config=dict(font_size=16),
            tab_width=4
        ).shift(DOWN*0.6)

        self.next_slide()

        self.play(Write(eq))
        self.play(Write(deq))
        self.next_slide()

        self.play(Transform(deq, MathTex(r"\frac{dF}{dx}=\frac{df}{dg}\Bigr\rvert_{g(h(x))}\cdot\frac{dg}{dh}\Bigr\rvert_{h(x)}\cdot\frac{dh}{dx}\Bigr\rvert_{x=x_0}").move_to(deq)))
        self.next_slide()

        self.play(FadeIn(implementation, shift=UP), FadeOut(eq, deq))

class ExpressionSwell(Slide):
    def construct(self):
        func = MathTex(r"h(x)=\frac{f(x)}{g(x)}")
        d1 = MathTex(r"h'(x)=\frac{f'(x)\cdot g(x)-g'(x)\cdot f(x)}{g(x)^2}")
        d2 = MathTex(r"h''(x)=\frac{\left(f''(x)g(x)+f'(x)g'(x)-g''(x)f(x)-g'(x)f'(x)\right)\cdot\left(g(x)^2\right) - \left(2g(x)g'(x)\right) \cdot \left(f'(x)g(x)-g'(x)f(x)\right)}{g(x)^4}", font_size=DEFAULT_FONT_SIZE*0.5)
        func.to_edge(UP, buff=1.5)
        d2.to_edge(DOWN, buff=1.5)

        title = Text("Expression swell", font_size=40)
        self.play(Succession(FadeIn(title.to_corner(UL, buff=0.5).shift(UP*0.2)), Write(func)))
        self.next_slide()

        self.play(TransformFromCopy(func, d1))
        self.wait(1.2)

        self.play(TransformFromCopy(d1, d2))

class SymbolicIssues(Slide):
    def construct(self):
        
        t1 = Text("Finite Differences", font_size=40)
        symlist1 = VGroup()
        marks1 = [True, False, False, False]
        texts1 = ["Simple", "Approximation", "Optimal h unclear", "Separate call for\neach parameter"]
        for m, t in zip(marks1, texts1):
            mark = Tex(r"\checkmark", font_size=60, color=GREEN) if m else Cross(scale_factor=0.2)
            row = VGroup(mark, Text(t, font_size=30)).arrange(RIGHT, buff=0.3)
            symlist1.add(row)
        symlist1.arrange(DOWN, buff=0.6, aligned_edge=LEFT)
        issues1 = VGroup(t1, symlist1).arrange(DOWN, buff=1)

        t2 = Text("Symbolic Differentiation", font_size=40)
        symlist2 = VGroup()
        marks2 = [False, True, False, False]
        texts2 = ["Expression swell", "Exact solutions", "Closed form", "Redundant calls"]
        for m, t in zip(marks2, texts2):
            mark = Tex(r"\checkmark", font_size=60, color=GREEN) if m else Cross(scale_factor=0.2)
            row = VGroup(mark, Text(t, font_size=30)).arrange(RIGHT, buff=0.3)
            symlist2.add(row)
        symlist2.arrange(DOWN, buff=0.6, aligned_edge=LEFT)
        issues2 = VGroup(t2, symlist2).arrange(DOWN, buff=1)

        VGroup(issues1, issues2).arrange(RIGHT, buff=2, aligned_edge=UP)
        self.add(issues1)

        self.wait(0.5)
        self.play(Succession(AddTextLetterByLetter(t2, run_time=1.5), *[FadeIn(row, shift=RIGHT*0.3) for row in symlist2], lag_ratio=0.8))

class ScalarCase(Slide):
    def construct(self):

        self.wait(0.3)
        equation = MathTex(r"y=\sin \frac14x^3", font_size=DEFAULT_FONT_SIZE).to_edge(UP, buff=1.2)
        self.play(Write(equation))

        self.wait(2)
        title = Text("Computational Graph", font_size=40).to_corner(UL, buff=0.2).shift(RIGHT*0.2)
        self.play(Write(title))
        self.wait()

        # Circles
        nodes = VGroup([Circle(radius=0.45, color=WHITE, fill_opacity=0.3) for _ in range(4)]).arrange(RIGHT, buff=2.4)

        # Variable names in circles
        variables = list()
        primals = list()
        tangents = list()
        tangents_reverse = list()
        for c, name, pr, tg, rtg in zip(nodes, ["x", "u", "v", "y"], ["2", "8", "2", "0.74"], ["1", "12", "3", r"3\cos2"], [r"3\cos2", r"\frac{\cos2}4", r"\cos2", "1"]):
            variables.append(MathTex(name).move_to(c))
            primals.append(MathTex(pr).move_to(variables[-1].get_center()+UP))
            tangents.append(MathTex(tg, color=TEAL_B).move_to(variables[-1].get_center()+DOWN))
            tangents_reverse.append(MathTex(rtg, color=RED_B, font_size=35).move_to(variables[-1].get_center()+DOWN))
        primals[-1].font_size=33
        tangents[-1].font_size=33
        tangents_reverse[-1].font_size=DEFAULT_FONT_SIZE

        # Arrows connecting circles
        arrows = [Arrow(start=nodes[i].get_right(), end=nodes[i+1].get_left(), buff=0.1) for i in range(len(nodes)-1)]

        # Equations of the intermediate variables
        intermediate_equations = [MathTex(eq, font_size=40).move_to(arrow.get_center()+UP*0.7) for arrow, eq in zip(arrows, [r"x^3=u", r"\frac14 u = v", r"\sin v=y"])]
        intermediate_derivatives = [MathTex(eq, font_size=40, color=TEAL_A).move_to(arrow.get_center()+DOWN*0.7) for arrow, eq in zip(arrows, [r"\dot{x}\cdot3x^2=\dot{u}", r"\dot{u}\cdot\frac14  = \dot{v}", r"\dot{v} \cdot \cos v= \dot{y}"])]
        intermediate_derivatives_reverse = [MathTex(eq, font_size=40, color=RED_A).move_to(arrow.get_center()+DOWN*0.7) for arrow, eq in zip(arrows, [r"\dot{x}=\dot{u}\cdot3x^2", r"\dot{u}  = \dot{v}\cdot\frac14", r"\dot{v} = \dot{y}\cdot \cos v"])]

        self.play(LaggedStart(
            *[DrawBorderThenFill(node) for node in nodes], 
            *[Write(v) for v in variables], 
            *[GrowArrow(a) for a in arrows], 
        lag_ratio=0.15))
        self.wait(1)
        self.play(LaggedStart(*[Write(i_e) for i_e in intermediate_equations], lag_ratio=0.8))
        self.next_slide()

        self.play(Write(primals[0]))
        self.wait(1)
        for i in range(len(primals)-1):
            self.play(TransformFromCopy(primals[i], primals[i+1]))
            self.wait(0.4)
        self.next_slide()

        mode_description = VGroup(
            Text("Forward mode:", color="TEAL_B"),
            MathTex(r"\dot{w} = \frac{d w_i}{d x}=\frac{d w_i}{d w_{i-1}}\frac{d w_{i-1}}{d x}", color=TEAL_A)
        ).arrange(RIGHT, buff=0.5).to_edge(DOWN, buff=1)
        self.play(LaggedStart(*[Write(t) for t in mode_description], lag_ratio=2))
        self.wait(1)

        self.play(Write(tangents[0]))
        self.next_slide()

        self.play(LaggedStart(*[Write(i_e) for i_e in intermediate_derivatives], lag_ratio=0.8))
        self.next_slide()
        
        for i in range(len(tangents)-1):
            self.play(ReplacementTransform(tangents[i].copy(), tangents[i+1]), ReplacementTransform(primals[i].copy(), tangents[i+1]))
            self.wait(0.4)

        self.next_slide()

        self.play(Transform(tangents[-1], MathTex("-1.25", font_size=33, color=TEAL_D).move_to(tangents[-1])))
        self.wait()
        self.play(Indicate(tangents[-1]))
        self.next_slide()

        implementation = Code(
                    os.path.join("code_snippets","Automatic_implementation.py"),
                    language="python",
                    background="window",
                    background_config={"stroke_color": "maroon"},
                    paragraph_config=dict(font_size=16),
                    tab_width=4)
        self.play(FadeIn(implementation, shift=UP))
        self.next_slide()

        self.play(FadeOut(implementation, shift=DOWN))
        self.wait()

        self.play(Transform(mode_description, 
            VGroup(
                Text("Reverse mode:", color=RED_B),
                MathTex(r"\dot{w} = \frac{d y}{d w_i}=\frac{d w_{i+1}}{d w_i}\frac{d y}{d w_{i+1}}", color=RED_A)
            ).arrange(RIGHT, buff=0.5).to_edge(DOWN, buff=1)
        ))
        self.wait()
        self.play(*[FadeOut(t) for t in tangents])
        self.wait()
        self.play(Write(tangents_reverse[-1]))
        self.next_slide()

        self.play(LaggedStart(*[ReplacementTransform(id, idr) for id, idr in zip(intermediate_derivatives[::-1], intermediate_derivatives_reverse[::-1])], lag_ratio=0.8))
        self.next_slide()

        for i in range(len(tangents_reverse)-1, 0, -1):
            self.play(ReplacementTransform(tangents_reverse[i].copy(), tangents_reverse[i-1]), ReplacementTransform(primals[i-1].copy(), tangents_reverse[i-1]))
            self.wait(0.4)
        self.next_slide()

        self.play(Transform(tangents_reverse[0], MathTex("-1.25", font_size=33, color=RED_D).move_to(tangents_reverse[0])))
        self.wait()
        self.play(Indicate(tangents_reverse[0]))
        self.next_slide()

def new_node(label, c, tc):
    return VGroup(
        Circle(radius=0.4, color=c, fill_opacity=0.2),
        MathTex(label, font_size=42, color=tc))

def new_layer(*labels, vp, c, tc):
    return VGroup([new_node(l, c, tc) for l in labels]).arrange(DOWN, buff=vp)

def add_arrow(start, end):
    return Arrow(start=start.get_right(), end=end.get_left(), stroke_width=3, tip_length=0.2, buff=0.1)

def init_network(c, tc, vp=2, hp=3, forward=True):
    layer1 = new_layer("x_1", "x_2", "x_3", vp=vp-0.2*int(not forward), c=c, tc=tc)
    layer2 = new_layer("w_1", "w_2", vp=vp+0.5*int(not forward), c=c, tc=tc)
    layer3 = new_layer("y_1", "y_2", vp=vp+0.5*int(not forward), c=c, tc=tc)
    layers = VGroup(layer1, layer2, layer3).arrange(RIGHT, buff=hp)

    x1, x2, x3 = layer1
    w1, w2 = layer2
    y1, y2 = layer3

    all_nodes = dict(zip(("x1", "x2", "x3", "w1", "w2", "y1", "y2"), (x1, x2, x3, w1, w2, y1, y2)))
    all_values = dict()
    all_derivatives = dict()
    derivative_values = ("0", "1", "0", r"\dot{x}_1+\dot{x}_2", r"\dot{x}_2x_3+\dot{x}_3x_2", r"\frac{\dot{w}_1w_2-\dot{w}_2w_1}{w_2^2}", r"\cos w_2 \cdot \dot{w}_2") if forward else (r"\frac{\partial y_1}{\partial x_1}",r"\frac{\partial y_1}{\partial x_2}",r"\frac{\partial y_1}{\partial x_3}", r"\frac{\partial y}{\partial w_1}",r"\frac{\partial y_1}{\partial w_2}+\frac{\partial y_2}{\partial w_2}", "1", "0")
    for (name, node), value, d in zip(all_nodes.items(), ("-1", "3", "2", "2", "6", "1/3", "-0.28"), derivative_values):
        all_values[name] = MathTex(value, font_size=40).next_to(node, UP)
        all_derivatives[name] = MathTex(d, font_size=40, color=PURE_YELLOW).next_to(node, DOWN)
    
    arrow_indexes = [(x1, w1), (x2, w1), (x2, w2), (x3, w2), (w2, y1), (w1, y1), (w2, y2)]
    arrows = VGroup(*[add_arrow(n1, n2) for n1, n2 in arrow_indexes])
    
    operators = VGroup(
        MathTex("+", font_size=30).next_to(w1, LEFT, buff=0.6),
        MathTex(r"\times", font_size=30).next_to(w2, LEFT, buff=0.6),
        MathTex(r"\div", font_size=30).next_to(y1, LEFT, buff=0.6).shift(DOWN*0.3),
        MathTex(r"\sin", font_size=30).next_to(arrows[-1], UP, buff=0.1),
    )
    network = VGroup(layers, arrows, *all_values.values(), *all_derivatives.values(), operators)
    return network, layers, arrows, all_values, all_derivatives, operators

class MultiCase(Slide):
    def construct(self):

        function_def = MathTex(r"\mathbb{R}^3\to\mathbb{R}^2:", font_size=38)
        function_eq = VGroup(MathTex(r"f(\mathbf{x})=", font_size=40), Matrix([[r"\frac{x_1+x_2}{x_2x_3}"], [r"\sin (x_2x_3)"]])).arrange(RIGHT)
        function_all = VGroup(function_def, function_eq).arrange(RIGHT, buff=1)
        base_eq = MathTex(r"\mathbf{x_0}=(-1, 3, 2)^T", font_size=40)
        partial = MathTex(r"\frac{\partial f}{\partial x_2}=\thickspace???", font_size=40)

        equations = VGroup(function_all, partial, base_eq).arrange(DOWN, buff=1)
        small_equations = VGroup(function_eq.copy().scale(0.4), partial.copy().scale(0.7), base_eq.copy().scale(0.6)).arrange(DOWN, buff=1).to_edge(LEFT)

        network, layers, arrows, all_values, all_derivatives, operators = init_network(BLUE_B, BLUE_A)

        all_values["y2"].font_size=35
        all_derivatives["y2"].font_size=35
        all_derivatives["y1"].font_size=30
        all_derivatives["y1"].shift(UP*0.2)
        
        network.next_to(small_equations, RIGHT, buff=1.3)

        self.play(LaggedStart(*[Write(e) for e in equations], lag_ratio=1.7))
        self.next_slide()

        self.play(ReplacementTransform(equations, small_equations))
        self.wait()

        self.play(LaggedStart(*[LaggedStart(*[DrawBorderThenFill(node) for node in layer]) for layer in layers], *[GrowArrow(arr) for arr in arrows], *[Write(sign) for sign in operators], lag_ratio=0.2))
        self.wait()

        title = Text("Forward mode", font_size=50, color=TEAL_B).next_to(arrows[4], UP, buff=1.7)
        self.play(Write(title))
        self.wait(2)

        self.play(*[TransformFromCopy(small_equations[2], all_values[node]) for node in ("x1", "x2", "x3")], run_time=1.2, rate_func=rate_functions.smooth)
        self.wait(0.5)

        self.play(
            ReplacementTransform(all_values["x1"].copy(), all_values["w1"]),
            ReplacementTransform(all_values["x2"].copy(), all_values["w1"]),
            ReplacementTransform(all_values["x2"].copy(), all_values["w2"]),
            ReplacementTransform(all_values["x3"].copy(), all_values["w2"]),
        )
        self.wait(0.5)

        self.play(
            ReplacementTransform(all_values["w1"].copy(), all_values["y1"]),
            ReplacementTransform(all_values["w2"].copy(), all_values["y1"]),
            ReplacementTransform(all_values["w2"].copy(), all_values["y2"]),
        )
        self.next_slide()

        self.play(*[TransformFromCopy(small_equations[1], all_derivatives[node]) for node in ("x1", "x2", "x3")], run_time=1.2, rate_func=rate_functions.smooth)
        self.next_slide()

        self.play(
            ReplacementTransform(all_derivatives["x1"].copy(), all_derivatives["w1"]),
            ReplacementTransform(all_derivatives["x2"].copy(), all_derivatives["w1"]),
        )
        self.next_slide()
        self.play(Transform(all_derivatives["w1"], MathTex("1", font_size=40, color=PURE_YELLOW).move_to(all_derivatives["w1"])))
        self.next_slide()

        self.play(
            ReplacementTransform(all_values["x2"].copy(), all_derivatives["w2"]),
            ReplacementTransform(all_values["x3"].copy(), all_derivatives["w2"]),
            ReplacementTransform(all_derivatives["x2"].copy(), all_derivatives["w2"]),
            ReplacementTransform(all_derivatives["x3"].copy(), all_derivatives["w2"]),
        )
        self.next_slide()
        self.play(Transform(all_derivatives["w2"], MathTex(r"1\cdot2+0\cdot3", font_size=40, color=PURE_YELLOW).move_to(all_derivatives["w2"])))
        self.next_slide()
        self.play(Transform(all_derivatives["w2"], MathTex(r"2", font_size=40, color=PURE_YELLOW).move_to(all_derivatives["w2"])))
        self.next_slide()

        self.play(
            ReplacementTransform(all_values["w1"].copy(), all_derivatives["y1"]),
            ReplacementTransform(all_values["w2"].copy(), all_derivatives["y1"]),
            ReplacementTransform(all_derivatives["w1"].copy(), all_derivatives["y1"]),
            ReplacementTransform(all_derivatives["w2"].copy(), all_derivatives["y1"]),
        )
        self.next_slide()
        self.play(Transform(all_derivatives["y1"], MathTex(r"\frac{1\cdot6-2\cdot2}{36}", font_size=30, color=PURE_YELLOW).move_to(all_derivatives["y1"])))
        self.next_slide()
        self.play(Transform(all_derivatives["y1"], MathTex(r"\frac{1}{18}", font_size=30, color=PURE_YELLOW).move_to(all_derivatives["y1"])))
        self.next_slide()

        self.play(ReplacementTransform(all_values["w2"].copy(), all_derivatives["y2"]), 
                  ReplacementTransform(all_derivatives["w2"].copy(), all_derivatives["y2"]))
        self.next_slide()
        self.play(Transform(all_derivatives["y2"], MathTex(r"\cos6 \cdot 2", font_size=35, color=PURE_YELLOW).move_to(all_derivatives["y2"])))
        self.next_slide()
        self.play(Transform(all_derivatives["y2"], MathTex(r"1.92", font_size=35, color=PURE_YELLOW).move_to(all_derivatives["y2"])))
        self.next_slide()

        d1 = all_derivatives["y1"].copy()
        d2 = all_derivatives["y2"].copy()
        self.add(d1, d2)
        jac = VGroup(
            MathTex(r"\frac{\partial f_1}{\partial x_1}", font_size=38),
            MathTex(r"\frac{\partial f_1}{\partial x_2}", font_size=38),
            MathTex(r"\frac{\partial f_1}{\partial x_3}", font_size=38),
            MathTex(r"\frac{\partial f_2}{\partial x_1}", font_size=38),
            MathTex(r"\frac{\partial f_1}{\partial x_2}", font_size=38),
            MathTex(r"\frac{\partial f_2}{\partial x_3}", font_size=38)
        ).arrange_in_grid(2, 3)
        jacobian = VGroup(MathTex(r"\mathcal{J}(\mathbf{x_0})="), MathTex("(", font_size=60).stretch_to_fit_height(2), jac, MathTex(")", font_size=60).stretch_to_fit_height(2)).arrange(RIGHT)
        self.play(Succession(FadeOut(network), LaggedStart(title.animate.center().to_edge(UP, buff=0.8), Create(jacobian))))
        self.wait()
        self.play(d1.animate.move_to(jac[1]), d2.animate.move_to(jac[4]), FadeOut(jac[1]), FadeOut(jac[4]))
        self.next_slide()
        jac[1].set_opacity_by_tex("", 0, 0)
        jac[4].set_opacity_by_tex("", 0, 0)
        self.play(FadeOut(jacobian, d1, d2), Transform(title, Text("Reverse mode", font_size=50, color=RED_B).move_to(title)))

class Reverse(Slide):

    def construct(self):
        title = Text("Reverse mode", font_size=50, color=RED_B).to_edge(UP, buff=0.8)

        small_equations = VGroup(
            VGroup(MathTex(r"f(\mathbf{x})=", font_size=40), Matrix([[r"\frac{x_1+x_2}{x_2x_3}"], [r"\sin (x_2x_3)"]])).arrange(RIGHT).scale(0.4), 
            MathTex(r"\frac{\partial f}{\partial x_2}=\thickspace???", font_size=40).scale(0.7), 
            MathTex(r"\mathbf{x_0}=(-1, 3, 2)^T", font_size=40).scale(0.6)
        ).arrange(DOWN, buff=1).to_edge(LEFT)

        self.add(title, small_equations)
        self.play(title.animate.to_corner(UR, buff=0.5).shift(UP*0.35))
        
        network, layers, arrows, all_values, all_derivatives, operators = init_network(RED_A, RED_D, forward=False)
        network.shift(RIGHT*0.7).shift(UP*0.3)

        self.play(LaggedStart(*[LaggedStart(*[DrawBorderThenFill(node) for node in layer], lag_ratio=0.2) for layer in layers], *[GrowArrow(arr) for arr in arrows], *[Write(sign) for sign in operators], *[Write(v) for v in all_values.values()], lag_ratio=0.15))
        self.wait()
        self.play(Write(all_derivatives["y1"]), Write(all_derivatives["y2"]), Transform(small_equations[1], MathTex(r"\frac{\partial f_1}{\partial x}=\thickspace???", font_size=40*0.7).move_to(small_equations[1])))
        self.wait()
        self.play(Indicate(small_equations[1]))
        self.next_slide()
        
        self.play(ReplacementTransform(all_derivatives["y1"].copy(), all_derivatives["w1"]),)
        self.next_slide()
        self.play(Transform(all_derivatives["w1"], MathTex(r"\frac{1}{w_2}\cdot\dot{y}_1", font_size=40, color=PURE_YELLOW).move_to(all_derivatives["w1"])))
        self.next_slide()
        self.play(
            Transform(all_derivatives["w1"], MathTex(r"\frac{1}{6}", font_size=40, color=PURE_YELLOW).move_to(all_derivatives["w1"])),
        )
        self.next_slide()

        self.play(
            ReplacementTransform(all_derivatives["y1"].copy(), all_derivatives["w2"]),
            ReplacementTransform(all_derivatives["y2"].copy(), all_derivatives["w2"]),
        )
        self.next_slide()
        self.play(Transform(all_derivatives["w2"], MathTex(r"\frac{-w_1}{w_2^2}\cdot\dot{y}_1+0", font_size=40, color=PURE_YELLOW).move_to(all_derivatives["w2"])))
        self.next_slide()
        self.play(
            Transform(all_derivatives["w2"], MathTex(r"\frac{-1}{18}", font_size=40, color=PURE_YELLOW).move_to(all_derivatives["w2"])),
        )
        self.next_slide()

        self.play(ReplacementTransform(all_derivatives["w1"].copy(), all_derivatives["x1"]),)
        self.next_slide()
        self.play(Transform(all_derivatives["x1"], MathTex(r"\frac{\partial w_1}{\partial x_1}\frac{\partial y}{\partial w_1}", font_size=40, color=PURE_YELLOW).move_to(all_derivatives["x1"])))
        self.next_slide()
        self.play(Transform(all_derivatives["x1"], MathTex(r"1\cdot\dot{w}_1", font_size=40, color=PURE_YELLOW).move_to(all_derivatives["x1"])))
        self.next_slide()
        self.play(
            Transform(all_derivatives["x1"], MathTex(r"\frac{1}{6}", font_size=40, color=PURE_YELLOW).move_to(all_derivatives["x1"])),
        )
        self.next_slide()


        self.play(
            ReplacementTransform(all_derivatives["w1"].copy(), all_derivatives["x2"]),
            ReplacementTransform(all_derivatives["w2"].copy(), all_derivatives["x2"]),
        )
        self.next_slide()
        self.play(Transform(all_derivatives["x2"], MathTex(r"\frac{\partial w_1}{\partial x_2}\frac{\partial y_1}{\partial w_1} + \frac{\partial w_2}{\partial x_2}\frac{\partial y_1}{\partial w_2}", font_size=35, color=PURE_YELLOW).move_to(all_derivatives["x2"])))
        self.next_slide()
        self.play(Transform(all_derivatives["x2"], MathTex(r"1\cdot\frac{\partial y_1}{\partial w_1} + x_3\cdot\frac{\partial y_1}{\partial w_2}", font_size=38, color=PURE_YELLOW).move_to(all_derivatives["x2"])))
        self.next_slide()
        self.play(Transform(all_derivatives["x2"], MathTex(r"1\cdot\dot{w}_1 + x_3\cdot\dot{w}_2", font_size=40, color=PURE_YELLOW).move_to(all_derivatives["x2"])))
        self.next_slide()
        self.play(
            Transform(all_derivatives["x2"], MathTex(r"1\cdot\frac16 + 2\cdot\frac{-1}{18}", font_size=40, color=PURE_YELLOW).move_to(all_derivatives["x2"])),
        )
        self.next_slide()
        self.play(Transform(all_derivatives["x2"], MathTex(r"\frac{1}{18}", font_size=40, color=PURE_YELLOW).move_to(all_derivatives["x2"])))
        self.next_slide()
        
        self.play(ReplacementTransform(all_derivatives["w2"].copy(), all_derivatives["x3"]),)
        self.next_slide()
        self.play(Transform(all_derivatives["x3"], MathTex(r"\frac{\partial w_2}{\partial x_3}\frac{\partial y}{\partial w_2}", font_size=35, color=PURE_YELLOW).move_to(all_derivatives["x3"])))
        self.next_slide()
        self.play(Transform(all_derivatives["x3"], MathTex(r"x_2\cdot\dot{w}_2", font_size=40, color=PURE_YELLOW).move_to(all_derivatives["x3"])))
        self.next_slide()
        self.play(
            Transform(all_derivatives["x3"], MathTex(r"\frac{-1}{6}", font_size=40, color=PURE_YELLOW).move_to(all_derivatives["x3"])),
        )
        self.next_slide()


        d1 = all_derivatives["x1"].copy()
        d2 = all_derivatives["x2"].copy()
        d3 = all_derivatives["x3"].copy()
        self.add(d1, d2, d3)
        jac = VGroup(
            MathTex(r"\frac{\partial f_1}{\partial x_1}", font_size=38),
            MathTex(r"\frac{\partial f_1}{\partial x_2}", font_size=38),
            MathTex(r"\frac{\partial f_1}{\partial x_3}", font_size=38),
            MathTex(r"\frac{\partial f_2}{\partial x_1}", font_size=38),
            MathTex(r"\frac{\partial f_1}{\partial x_2}", font_size=38),
            MathTex(r"\frac{\partial f_2}{\partial x_3}", font_size=38)
        ).arrange_in_grid(2, 3)
        jacobian = VGroup(MathTex(r"\mathcal{J}(\mathbf{x_0})="), MathTex("(", font_size=60).stretch_to_fit_height(2), jac, MathTex(")", font_size=60).stretch_to_fit_height(2)).arrange(RIGHT)
        self.play(Succession(FadeOut(network), LaggedStart(title.animate.center().to_edge(UP, buff=0.8), Create(jacobian))))
        self.wait()
        self.play(d1.animate.move_to(jac[0]), d2.animate.move_to(jac[1]), d3.animate.move_to(jac[2]), FadeOut(jac[0]), FadeOut(jac[1]), FadeOut(jac[2]))
        self.next_slide()


class Summary(Slide):
    def construct(self) -> None:

        forward = VGroup(
            Text("Forward accumulation", color=TEAL_B),
            MathTex(r"\dot{w_i}=\frac{\partial w_i}{\partial x}=\frac{\partial w_i}{\partial w_{i-1}}\frac{\partial w_{i-1}}{\partial x}", color=TEAL_A),
            MathTex(r"\text{Determines } \mathcal{J}_j", color=TEAL_A),
            MathTex(r"f:\mathbb{R}^n\to\mathbb{R}^m \text{ with } n << m", color=TEAL_A)
        ).arrange(DOWN, buff=0.8)

        reverse = VGroup(
            Text("Reverse accumulation", color=RED_B),
            MathTex(r"\dot{w_i}=\frac{\partial y}{\partial w_{i}}=\frac{\partial y}{\partial w_{i+1}}\frac{\partial w_{i+1}}{\partial w_{i}}", color=RED_A),
            MathTex(r"\text{Determines } \mathcal{J}_i=\nabla f_i", color=RED_A),
            MathTex(r"f:\mathbb{R}^n\to\mathbb{R}^m \text{ with } n >> m", color=RED_A)
        ).arrange(DOWN, buff=0.8)

        VGroup(forward, reverse).arrange(RIGHT, buff=1, aligned_edge=UP)

        for f, r, in zip(forward, reverse):
            self.play(LaggedStart(Write(f), Write(r), lag_ratio=0.8))
            self.next_slide()

class Presentation(Slide):
    def construct(self):
        all_slides = [Title, Numerical, NumericalIssues, Symbolic, ExpressionSwell, SymbolicIssues, ScalarCase, MultiCase, Reverse, Summary, EndCard]
        for sl in all_slides:
            sl.construct(self)
            self.next_slide()
            sl.clear(self)