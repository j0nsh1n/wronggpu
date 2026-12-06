# SPDX-License-Identifier: GPL-3.0-only
"""The Fast input and output forms (k_approx a1: KI_HWMATH; a2: KO_APPROX) drop the rounding barriers; every other
kernel keeps them (host check, no GPU, nothing compiled).

The barriers are opaque zeros that keep the driver from fusing or regrouping a product HIP rounds on its own. Each one
that Fast may drop is defined twice, inside one `#if <switch>` / `#else` pair: the identity (or a literal 0) for Fast, the
opaque form otherwise. Only the __a1 kernels set KI_HWMATH and only the __a2 kernels set KO_APPROX.
Run: python -m unittest clean.k.tests.test_k_fast_barriers
"""
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, "clean", "dx12"))
import build_dx12 as B  # noqa: E402

KDX = os.path.join(ROOT, "clean", "k", "dx12")
K_IN = os.path.join(KDX, "kernels", "k_in.hlsl")
K_OUT = os.path.join(KDX, "kernels", "k_out.hlsl")

# (file, switch line, definition pattern, Fast bodies, exact bodies)
GATES = (
    (os.path.join(KDX, "hlsl", "k_out.hlsli"), "#if KO_APPROX", r"^#define ko_z (.*)$", ["0u"], ["ko_zo"]),
    (os.path.join(KDX, "hlsl", "k_fp.hlsli"), "#if defined(KI_HWMATH) && KI_HWMATH",
     r"^float4? kf_rb4?\(float4? x\) \{ return (.*?); \}$", ["x", "x"], ["kf_opq(x)", "kf_opq4(x)"]),
    (K_IN, "#if KI_HWMATH", r"^float3 kf_opq3\(float3 x\) \{ return (.*?); \}", ["x"],
     ["asfloat(asuint(x) ^ kf_opq_z_)"]),
)
# (kernel file, define, name suffix of the forms that set it)
SWITCHES = ((K_IN, "KI_HWMATH", "__a1"), (K_OUT, "KO_APPROX", "__a2"))


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def gate_block(text, switch, pattern):
    """(Fast text, exact text) of the one `switch` / #else / #endif block that defines `pattern`; None unless there is
    exactly one."""
    blocks = [b for b in re.findall(r"^" + re.escape(switch) + r"\n(.*?)^#else\n(.*?)^#endif", text, re.M | re.S)
              if re.search(pattern, b[0] + b[1], re.M)]
    return blocks[0] if len(blocks) == 1 else None


def gate_bodies(text, switch, pattern):
    """(Fast bodies, exact bodies) of `pattern`'s definitions inside their `switch` / #else / #endif block; None when
    there is not exactly one such block or the pattern is defined anywhere outside it."""
    block = gate_block(text, switch, pattern)
    if block is None:
        return None
    fast = re.findall(pattern, block[0], re.M)
    exact = re.findall(pattern, block[1], re.M)
    if len(re.findall(pattern, text, re.M)) != len(fast) + len(exact):
        return None
    return fast, exact


def switch_errors(decls, define, suffix):
    """Kernels whose name and setting of `define` disagree: the suffix forms must set it to 1, every other form must
    not set it."""
    bad = []
    for d in decls:
        want = "1" if d["name"].endswith(suffix) else None
        if d["defines"].get(define) != want:
            bad.append(d["name"])
    return bad


class TestKFastBarriers(unittest.TestCase):
    def test_barriers_dropped_in_fast_forms_only(self):
        for path, switch, pattern, fast, exact in GATES:
            with self.subTest(file=os.path.basename(path)):
                self.assertEqual(gate_bodies(read(path), switch, pattern), (fast, exact))

    def test_output_zero_stays_opaque(self):
        """0 x in the colour transform keeps NaN for inf x in every form: ko_zero reads the always-opaque ko_zo."""
        text = read(GATES[0][0])
        self.assertRegex(text, r"(?m)^#define ko_zo \(wg_grid_ >> 31\)$")
        self.assertRegex(text, r"(?m)^float ko_zero\(\) \{ return asfloat\(ko_zo\); \}$")

    def test_switch_set_only_in_fast_forms(self):
        for path, define, suffix in SWITCHES:
            decls = B.kernel_decls(path)
            with self.subTest(define=define):
                self.assertTrue(any(d["name"].endswith(suffix) for d in decls))
                self.assertEqual(switch_errors(decls, define, suffix), [])

    def test_checks_see_an_ungated_identity(self):
        """Negative controls: an identity outside its block, an exact form without its barrier, and an exact kernel
        that sets a Fast switch each fail."""
        for path, switch, pattern, fast, exact in GATES:
            text = read(path)
            with self.subTest(file=os.path.basename(path)):
                fast_text, exact_text = gate_block(text, switch, pattern)
                ungated = text + re.search(pattern, fast_text, re.M).group(0) + "\n"
                self.assertIsNone(gate_bodies(ungated, switch, pattern))
                exact_line = re.search(pattern, exact_text, re.M).group(0)
                stripped = text.replace(exact_line, exact_line.replace(exact[0], fast[0]), 1)
                self.assertNotEqual(gate_bodies(stripped, switch, pattern), (fast, exact))
        for path, define, suffix in SWITCHES:
            decls = B.kernel_decls(path)
            exact_one = next(d for d in decls if not d["name"].endswith(suffix))
            leaked = [dict(d, defines=dict(d["defines"], **{define: "1"})) if d is exact_one else d for d in decls]
            self.assertEqual(switch_errors(leaked, define, suffix), [exact_one["name"]])


if __name__ == "__main__":
    unittest.main()
