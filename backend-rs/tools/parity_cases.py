"""
Parity cases: (name, schema id, {input index: value | "img:<rgb|rgba|gray>"}, [tolerance]).
"""

CASES = [
    ("view_rgb", "chainner:image:view", {0: "img:rgb"}),
    ("view_rgba", "chainner:image:view", {0: "img:rgba"}),
    ("view_gray", "chainner:image:view", {0: "img:gray"}),
    ("math_add", "chainner:utility:math", {0: "add", 1: 2.5, 2: 4}),
    ("math_pow_neg", "chainner:utility:math", {0: "pow", 1: -8, 2: 0.5}),
    ("math_mod", "chainner:utility:math", {0: "mod", 1: -7, 2: 3}),
    ("math_expr", "chainner:utility:math_expression", {0: "sqrt(a**2+b**2) // 1 + round(2.5)", 1: 3, 2: 4}),
    ("random", "chainner:utility:random_number", {0: 0, 1: 1000, 2: 1234}),
    ("derive_seed", "chainner:utility:derive_seed", {0: 42, 1: "abc", 2: 7}),
    ("text_pattern", "chainner:utility:text_pattern", {0: "{1}-{{x}}-{2}", 1: "a", 2: "b"}),
    ("text_pad_center", "chainner:utility:text_padding", {0: "abc", 1: 8, 2: "*", 3: "center"}),
    ("text_slice", "chainner:utility:text_slice", {0: "hello world", 1: 1, 2: -5, 3: 3}),
    ("regex_replace", "chainner:utility:regex_replace", {0: "a1b22c333", 1: "(?P<n>\\d+)", 2: "<{n}>", 3: 0}),
    ("round_power", "chainner:utility:math_round", {0: 70, 1: "Round", 2: "Power of...", 4: 2}),
    ("parse_hex", "chainner:utility:parse_number", {0: "0x1f", 1: 16}),
]
