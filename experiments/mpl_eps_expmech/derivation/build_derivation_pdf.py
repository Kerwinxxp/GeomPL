"""Typeset the derivation (same content as derivation.tex) into derivation.pdf without a TeX installation.

Text and mathematics are set with matplotlib (STIX fonts, mathtext) with greedy line breaking on measured
widths; display equations are centred and numbered. Conventions that make mathtext look like LaTeX:
primes are typed as ' and converted to the prime character inside math; display fractions use \\dfrac;
inline sums use \\Sigma so that their limits stay on the line.
Run: python experiments/mpl_eps_expmech/derivation/build_derivation_pdf.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42})

HERE = Path(__file__).resolve().parent
PAGE_W, PAGE_H = 8.5, 11.0
ML, MR, MT, MB = 1.05, 1.05, 1.0, 1.05
TEXT_W = PAGE_W - ML - MR
SIZE, LEAD = 11.0, 1.45
EQ_SIZE = 11.5
PRIME = "′"
QED = "□"


def fix(s):
    """Inside $...$ replace the ASCII apostrophe by the prime character (tighter in mathtext)."""
    out, inmath = [], False
    for ch in s:
        if ch == "$":
            inmath = not inmath
            out.append(ch)
        elif ch == "'" and inmath:
            out.append(PRIME)
        else:
            out.append(ch)
    return "".join(out)


class Doc:
    def __init__(self, path):
        self.pdf = PdfPages(path)
        self.fig = None
        self.page = 0
        self.cache = {}
        self.newpage()

    def _finish(self):
        self.fig.text(0.5, 0.6 / PAGE_H, str(self.page), ha="center", va="center", fontsize=10)
        self.pdf.savefig(self.fig)
        plt.close(self.fig)

    def newpage(self):
        if self.fig is not None:
            self._finish()
        self.fig = plt.figure(figsize=(PAGE_W, PAGE_H))
        self.rend = self.fig.canvas.get_renderer()
        self.y = PAGE_H - MT
        self.page += 1

    def close(self):
        self._finish()
        self.pdf.close()

    def measure(self, s, size, **kw):
        key = (s, size, tuple(sorted(kw.items())))
        if key not in self.cache:
            t = self.fig.text(0, 0, s, fontsize=size, **kw)
            bb = t.get_window_extent(self.rend)
            t.remove()
            self.cache[key] = (bb.width / self.fig.dpi, bb.height / self.fig.dpi)
        return self.cache[key]

    def put(self, x, y, s, size=SIZE, **kw):
        self.fig.text(x / PAGE_W, y / PAGE_H, s, fontsize=size, **kw)

    def need(self, h):
        if self.y - h < MB:
            self.newpage()

    def skip(self, h):
        self.y -= h

    @staticmethod
    def tokens(s):
        out, buf, inmath = [], "", False
        for ch in s:
            if ch == "$":
                inmath = not inmath
                buf += ch
            elif ch == " " and not inmath:
                if buf:
                    out.append(buf)
                    buf = ""
            else:
                buf += ch
        if buf:
            out.append(buf)
        return out

    def wrap(self, s, width, first_width, size):
        space = self.measure("a a", size)[0] - self.measure("aa", size)[0]
        lines, cur, curw = [], [], 0.0
        for tok in self.tokens(s):
            w = self.measure(tok, size)[0]
            limit = first_width if not lines else width
            if cur and curw + space + w > limit:
                lines.append(" ".join(cur))
                cur, curw = [tok], w
            else:
                curw = w if not cur else curw + space + w
                cur.append(tok)
        if cur:
            lines.append(" ".join(cur))
        return lines

    def para(self, s, head=None, style="bold", indent=0.0, label=None, size=SIZE, after=0.09, end=None):
        """One paragraph. head: run-in heading (bold or italic); label: item label hanging left of the indent."""
        s = fix(s)
        lead = size * LEAD / 72
        kw = dict(fontweight="bold") if style == "bold" else dict(fontstyle="italic")
        hw = 0.0
        if head:
            head = fix(head)
            hw = self.measure(head, size, **kw)[0] + 0.09
        width = TEXT_W - indent
        lines = self.wrap(s, width, width - hw, size) if s else [""]
        for k, line in enumerate(lines):
            self.need(lead)
            self.y -= lead
            x = ML + indent
            if k == 0:
                if label:
                    self.put(x - 0.09, self.y, label, size, ha="right", va="baseline")
                if head:
                    self.put(x, self.y, head, size, ha="left", va="baseline", **kw)
                    x += hw
            if line:
                self.put(x, self.y, line, size, ha="left", va="baseline")
        if end:
            self.put(PAGE_W - MR, self.y, end, size, ha="right", va="baseline")
        self.y -= after

    def title(self, lines):
        self.y -= 0.15
        for line in lines:
            self.y -= 0.34
            self.put(PAGE_W / 2, self.y, fix(line), 17, ha="center", va="baseline")
        self.y -= 0.42

    def section(self, s):
        self.need(1.0)
        self.y -= 0.42
        self.put(ML, self.y, fix(s), 13.5, ha="left", va="baseline", fontweight="bold")
        self.y -= 0.10

    def eq(self, tex, tag=None, size=EQ_SIZE, above=0.10, below=0.15):
        s = fix(f"${tex}$")
        w, h = self.measure(s, size)
        self.need(above + h + below)
        self.y -= above + h / 2
        self.put(ML + TEXT_W / 2, self.y, s, size, ha="center", va="center")
        if tag:
            self.put(PAGE_W - MR, self.y, tag, SIZE, ha="right", va="center")
        self.y -= h / 2 + below


def build():
    d = Doc(HERE / "derivation.pdf")
    P = r"\mathrm{Pr}"
    C = r"\mathcal{C}"
    d.title([r"Posterior of a Mechanism-Aware Adversary", r"and the Bound $\mathrm{mPL}\leq\varepsilon$"])

    # ---------------------------------------------------------------- 1
    d.section("1   Setting and notation")
    d.para(rf"Let ${C}=\{{c_1,\ldots,c_n\}}$ be a finite set of candidate locations and "
           rf"$d:{C}\times{C}\to[0,\infty)$ a metric on ${C}$ (great-circle distance, in units of 1000 km), with "
           r"$d(a,b)>0$ for $a\neq b$.", head="Secret space.")
    d.para("", head="Random variables.", after=0.02)
    for it in (rf"$L\in{C}$: the true location of the photograph (the secret).",
               r"$X=(R,E)$: the original image, split by a fixed region $S$ of the frame into the content $R$ of the "
               r"protected region (pixels inside $S$) and the exterior $E$ (pixels outside $S$).",
               rf"$L'\in{C}$: the fake location drawn by the mechanism.",
               r"$R'$: the re-rendered content of the protected region.",
               r"$Y=(R',E)$: the released image."):
        d.para(it, indent=0.34, label="•", after=0.02)
    d.skip(0.07)
    d.para(r"The joint distribution of $(L,R,E)$ is arbitrary. All variables take finitely many values, so "
           r"probabilities below are probability mass functions.")

    d.para(r"For $\varepsilon\geq 0$ the mechanism releases $Y=(R',E)$ in two steps.",
           head="Definition 1 (Mechanism).", after=0.03)
    d.para(r"Draw $L'$ from the exponential mechanism", head="Sampling.", style="italic", indent=0.34, label="1.",
           after=0.0)
    d.eq(r"W_\varepsilon(c'\mid a)\;=\;\dfrac{\exp\left(-\frac{\varepsilon}{2}\,d(a,c')\right)}{Z_\varepsilon(a)},"
         rf"\qquad Z_\varepsilon(a)\;=\;\sum_{{c\in{C}}}\exp\left(-\frac{{\varepsilon}}{{2}}\,d(a,c)\right),", "(1)")
    d.para(r"where $a$ is the realised value of $L$.", indent=0.34, after=0.03)
    d.para(r"Draw $R'$ from a rendering kernel $G(\,\cdot\mid c',e)$, where $c'$ and $e$ are the realised values of "
           r"$L'$ and $E$.", head="Rendering.", style="italic", indent=0.34, label="2.")

    d.para(rf"For all $a,c'\in{C}$ and all values $r,r',e$:",
           head="Assumption 1 (Structure of the mechanism).", after=0.0)
    d.eq(P + r"(L'=c'\mid L=a,\,R=r,\,E=e)\;=\;W_\varepsilon(c'\mid a),", "(A1)", below=0.03)
    d.eq(P + r"(R'=r'\mid L'=c',\,L=a,\,R=r,\,E=e)\;=\;G(r'\mid c',e).", "(A2)", above=0.03)
    d.para(r"(A1) says that the sampling step uses only the true location; (A2) says that the renderer uses only "
           r"the fake location and the exterior, and never the true location or the original content of the region. "
           r"Both hold by construction of Definition 1.")

    d.para(rf"The adversary observes the release $Y=(r',e)$ and knows $\varepsilon$, ${C}$, $d$, hence "
           r"$W_\varepsilon$, and the kernel $G$; it does not know $L$, $L'$ or $R$. Its belief before looking at the "
           r"protected region is", head="Adversary.", after=0.0)
    d.eq(r"\pi_e(a)\;=\;" + P + rf"(L=a\mid E=e),\qquad a\in{C}.", "(2)")

    d.para(r"For a release $y=(r',e)$ and $a\neq b$ with $\pi_e(a),\pi_e(b)>0$,",
           head="Definition 2 (Metric posterior leakage).", after=0.0)
    d.eq(r"\mathrm{mPL}_\varepsilon(a,b;\,y)\;=\;\dfrac{1}{d(a,b)}\;\left|\;\log\dfrac{" + P + r"(L=a\mid Y=y)}{" + P +
         r"(L=b\mid Y=y)}\;-\;\log\dfrac{\pi_e(a)}{\pi_e(b)}\;\right|.", "(3)")

    # ---------------------------------------------------------------- 2
    d.section(r"2   The exponential mechanism is $\varepsilon d$-metric private")
    d.para(rf"For all $a,b,c'\in{C}$ and all $\varepsilon\geq 0$,", head="Lemma 1.", after=0.0)
    d.eq(r"W_\varepsilon(c'\mid a)\;\leq\;e^{\,\varepsilon\,d(a,b)}\;W_\varepsilon(c'\mid b).", "(4)")
    d.para(r"By (1),", head="Proof.", style="italic", after=0.0)
    d.eq(r"\dfrac{W_\varepsilon(c'\mid a)}{W_\varepsilon(c'\mid b)}\;=\;\exp\left(\frac{\varepsilon}{2}\left[d(b,c')-"
         r"d(a,c')\right]\right)\cdot\dfrac{Z_\varepsilon(b)}{Z_\varepsilon(a)}.")
    d.para(r"The triangle inequality gives $d(b,c')-d(a,c')\leq d(a,b)$, so the first factor is at most "
           r"$e^{\varepsilon d(a,b)/2}$. For the second factor, the triangle inequality gives "
           r"$d(b,c)\geq d(a,c)-d(a,b)$ for every $c$, hence", after=0.0)
    d.eq(rf"Z_\varepsilon(b)\;=\;\sum_{{c\in{C}}}e^{{-\frac{{\varepsilon}}{{2}}d(b,c)}}\;\leq\;"
         rf"\sum_{{c\in{C}}}e^{{-\frac{{\varepsilon}}{{2}}\left[d(a,c)-d(a,b)\right]}}\;=\;"
         r"e^{\,\varepsilon d(a,b)/2}\,Z_\varepsilon(a).")
    d.para(r"Multiplying the two bounds yields (4).", end=QED)

    # ---------------------------------------------------------------- 3
    d.section("3   Posterior of the mechanism-aware adversary")
    d.para(r"Under Assumption 1, for every release $y=(r',e)$ with $" + P + rf"(Y=y)>0$ and every $a\in{C}$,",
           head="Proposition 1.", after=0.0)
    d.eq(P + rf"(L=a\mid R'=r',E=e)\;=\;\dfrac{{\pi_e(a)\,\sum_{{c'\in{C}}}W_\varepsilon(c'\mid a)\,G(r'\mid c',e)}}"
         rf"{{\sum_{{b\in{C}}}\pi_e(b)\,\sum_{{c'\in{C}}}W_\varepsilon(c'\mid b)\,G(r'\mid c',e)}}.", "(5)")
    d.para("", head="Proof.", style="italic", after=0.0)
    d.para("", head="Step 1 (Bayes' rule, conditionally on $E=e$).", style="italic", after=0.0)
    d.eq(P + r"(L=a\mid R'=r',E=e)\;=\;\dfrac{" + P + r"(R'=r'\mid L=a,E=e)\;\pi_e(a)}{" + P +
         r"(R'=r'\mid E=e)}.", "(6)")
    d.para(r"The denominator does not depend on $a$.")
    d.para("", head="Step 2 (law of total probability over the unobserved $L'$).", style="italic", after=0.0)
    d.eq(P + rf"(R'=r'\mid L=a,E=e)\;=\;\sum_{{c'\in{C}}}" + P + r"(L'=c'\mid L=a,E=e)\;" + P +
         r"(R'=r'\mid L'=c',L=a,E=e).", "(7)", size=11)
    d.para(r"Averaging (A1) and (A2) over the conditional distribution of $R$ given the conditioning events, which "
           r"leaves their right-hand sides unchanged,", head="Step 3 (structure of the mechanism).", style="italic",
           after=0.0)
    d.eq(P + r"(L'=c'\mid L=a,E=e)\;=\;W_\varepsilon(c'\mid a),\qquad " + P +
         r"(R'=r'\mid L'=c',L=a,E=e)\;=\;G(r'\mid c',e).", size=11)
    d.para(r"Substituting into (7) and then into (6),", after=0.0)
    d.eq(P + rf"(L=a\mid R'=r',E=e)\;\propto\;\pi_e(a)\sum_{{c'\in{C}}}W_\varepsilon(c'\mid a)\,G(r'\mid c',e),")
    d.para(rf"and normalising over $a\in{C}$ gives (5).", end=QED)

    # ---------------------------------------------------------------- 4
    d.section(r"4   The bound $\mathrm{mPL}\leq\varepsilon$")
    d.para(r"Under Assumption 1, for every $\varepsilon\geq 0$, every release $y=(r',e)$ with $" + P +
           r"(Y=y)>0$ and all $a\neq b$ with $\pi_e(a),\pi_e(b)>0$,", head="Theorem 1.", after=0.0)
    d.eq(r"\mathrm{mPL}_\varepsilon(a,b;\,y)\;\leq\;\varepsilon.")
    d.para(r"Write $g(c')=G(r'\mid c',e)\geq 0$ and "
           rf"$s(a)=\Sigma_{{c'\in{C}}}\,W_\varepsilon(c'\mid a)\,g(c')$. Since $" + P + r"(Y=y)>0$ and "
           r"$W_\varepsilon>0$, we have $s(a)>0$ for all $a$. By Proposition 1 the normalising constant and the prior "
           r"cancel in (3):", head="Proof.", style="italic", after=0.0)
    d.eq(r"\log\dfrac{" + P + r"(L=a\mid y)}{" + P + r"(L=b\mid y)}\;-\;\log\dfrac{\pi_e(a)}{\pi_e(b)}\;=\;"
         r"\log\dfrac{s(a)}{s(b)}.", "(8)")
    d.para(r"By Lemma 1, term by term,", after=0.0)
    d.eq(rf"s(a)\;=\;\sum_{{c'\in{C}}}W_\varepsilon(c'\mid a)\,g(c')\;\leq\;e^{{\,\varepsilon d(a,b)}}"
         rf"\sum_{{c'\in{C}}}W_\varepsilon(c'\mid b)\,g(c')\;=\;e^{{\,\varepsilon d(a,b)}}\,s(b),")
    d.para(r"and symmetrically $s(b)\leq e^{\varepsilon d(a,b)}s(a)$. Hence "
           r"$\left|\log\,(s(a)/s(b))\right|\leq\varepsilon\,d(a,b)$, and dividing by $d(a,b)$ gives the claim.",
           end=QED)

    d.para(r"Under the conditions of Theorem 1:", head="Corollary 1 (Limits).", after=0.03)
    d.para(r"If $\varepsilon=0$, then $" + P + r"(L=a\mid y)=\pi_e(a)$ and $\mathrm{mPL}_0(a,b;y)=0$.", indent=0.42,
           label="(i)", after=0.03)
    d.para(r"As $\varepsilon\to\infty$, $" + P + r"(L=a\mid y)\to\pi_e(a)\,g(a)\,/\,\Sigma_b\,\pi_e(b)\,g(b)$, and, if "
           r"$g(a),g(b)>0$, $\mathrm{mPL}_\varepsilon(a,b;y)\to\left|\log\,(g(a)/g(b))\right|\,/\,d(a,b)$.",
           indent=0.42, label="(ii)")
    d.para(r"(i) $W_0(c'\mid a)=1/n$ for every $a$, so $s(a)=\frac{1}{n}\,\Sigma_{c'}\,g(c')$ does not "
           r"depend on $a$ and (8) is zero. (ii) For $c'\neq a$, $d(a,c')>0$ and therefore "
           r"$W_\varepsilon(c'\mid a)\to 0$, while $W_\varepsilon(a\mid a)\to 1$; hence $s(a)\to g(a)$.",
           head="Proof.", style="italic", end=QED)

    # ---------------------------------------------------------------- 5
    d.section("5   Plug-in likelihood and the naive adversary")
    d.para(r"The kernel $G$ is not available in closed form. Let $q(\,\cdot\mid r',e)$ and $q(\,\cdot\mid e)$ denote "
           rf"the distributions over ${C}$ that a geolocation scorer outputs on the released image and on the "
           r"image whose protected region has been re-rendered without any location information (the erase image).")
    d.para(r"The scorer's outputs are the posterior of the rendering location before and after observing the "
           r"region: $q(c'\mid e)=\mathrm{Pr}_q(L'=c'\mid E=e)$ and "
           r"$q(c'\mid r',e)=\mathrm{Pr}_q(L'=c'\mid R'=r',E=e)$ under one joint law $\mathrm{Pr}_q$ in which "
           r"$R'\mid(L'=c',E=e)\sim G(\,\cdot\mid c',e)$.", head="Assumption 2 (Calibrated scorer).")
    d.para(r"Under Assumption 2, for all $c'$ with $q(c'\mid e)>0$,", head="Proposition 2 (Plug-in likelihood).",
           after=0.0)
    d.eq(r"G(r'\mid c',e)\;=\;\kappa(r',e)\;\dfrac{q(c'\mid r',e)}{q(c'\mid e)},\qquad "
         r"\kappa(r',e)\;=\;\mathrm{Pr}_q(R'=r'\mid E=e),", "(9)")
    d.para(r"where $\kappa$ does not depend on $c'$.")
    d.para(r"Bayes' rule under $\mathrm{Pr}_q$: "
           r"$q(c'\mid r',e)=G(r'\mid c',e)\,q(c'\mid e)\,/\,\mathrm{Pr}_q(R'=r'\mid E=e)$; solve for $G$.",
           head="Proof.", style="italic", end=QED)
    d.para(r"The right-hand side of (8) is unchanged when $g$ is multiplied by a constant. The experiments "
           r"therefore use", head="Remark 1 (What is used in the experiments).", after=0.0)
    d.eq(r"\hat{g}(c')\;=\;\dfrac{q(c'\mid r',e)}{q(c'\mid e)},\qquad\hat{\pi}_e(a)\;=\;q(a\mid e),\qquad"
         rf"\hat{{s}}(a)\;=\;\sum_{{c'\in{C}}}W_\varepsilon(c'\mid a)\,\hat{{g}}(c'),")
    d.para(r"and report $\widehat{\mathrm{mPL}}_\varepsilon(a,b;y)=\left|\log\,(\hat{s}(a)/\hat{s}(b))\right|\,/\,"
           r"d(a,b)$. The proof of Theorem 1 uses only $g\geq 0$ and $s>0$; consequently "
           r"$\widehat{\mathrm{mPL}}_\varepsilon\leq\varepsilon$ holds for any scorer, calibrated or not. "
           r"Assumption 2 is needed only to interpret $\hat{s}$ as the true posterior of Proposition 1.")
    d.para(r"An adversary that ignores the mechanism takes the scorer's output on the release as its posterior, "
           r"$\tilde{p}(a\mid y)=q(a\mid r',e)$, with the same prior $q(a\mid e)$. Its leakage is",
           head="Remark 2 (Naive adversary).", after=0.0)
    d.eq(r"\widetilde{\mathrm{mPL}}(a,b;y)\;=\;\dfrac{1}{d(a,b)}\left|\,\log\dfrac{q(a\mid r',e)}{q(b\mid r',e)}-"
         r"\log\dfrac{q(a\mid e)}{q(b\mid e)}\,\right|\;=\;\dfrac{1}{d(a,b)}\left|\,\log\dfrac{\hat{g}(a)}{\hat{g}(b)}"
         r"\,\right|,")
    d.para(r"which is the $\varepsilon\to\infty$ limit of the mechanism-aware adversary (Corollary 1(ii)) evaluated "
           r"on a release produced at finite $\varepsilon$. It does not depend on $\varepsilon$ through "
           r"$W_\varepsilon$, and Theorem 1 does not apply to it.")

    # ---------------------------------------------------------------- 6
    d.section("6   Aggregation")
    d.para(r"For one image with true location $L=\ell$ and exterior $e$, the reported quantities are the "
           r"expectations over the release of the pairwise leakage aggregated over the $\binom{n}{2}$ unordered "
           r"pairs:", after=0.0)
    d.eq(rf"\overline{{\mathrm{{mPL}}}}_\varepsilon\;=\;\sum_{{c'\in{C}}}W_\varepsilon(c'\mid\ell)\;\;"
         r"\mathbb{E}_{R'\sim G(\cdot\mid c',e)}\left[\;\binom{n}{2}^{-1}\sum_{\{a,b\}}"
         r"\mathrm{mPL}_\varepsilon\left(a,b;(R',e)\right)\right],", below=0.05)
    d.eq(rf"\mathrm{{mPL}}^{{\max}}_\varepsilon\;=\;\sum_{{c'\in{C}}}W_\varepsilon(c'\mid\ell)\;\;"
         r"\mathbb{E}_{R'\sim G(\cdot\mid c',e)}\left[\;\max_{\{a,b\}}\;"
         r"\mathrm{mPL}_\varepsilon\left(a,b;(R',e)\right)\right].", above=0.05)
    d.para(r"By Theorem 1 both are at most $\varepsilon$. The inner expectation is estimated by averaging the "
           r"scorer's log-outputs over the available renderer seeds.")
    d.close()
    print(HERE / "derivation.pdf", "pages", d.page)


if __name__ == "__main__":
    build()
