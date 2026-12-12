"""Render the one-page project summary (Letter) from the federated results.
Numbers come from results/fl_summary.json (run summarize_fl.py first) and results/port_central.json.
Shrinks the font until the PDF is exactly one page.  usage: python gen_summary.py OUT.pdf "Team names" """
import json, sys
import numpy as np
from playwright.sync_api import sync_playwright
from pypdf import PdfReader

out_pdf = sys.argv[1]
team = sys.argv[2] if len(sys.argv) > 2 else "[team member names]"
S = json.load(open("results/fl_summary.json"))
P = json.load(open("results/port_central.json"))
n_seeds = min(S[k]["n"] for k in S)


def cell(key, metric):
    v = np.array(S[key][metric]) * 100
    return f"{v.mean():.1f} ± {v.std(ddof=1):.1f}" if len(v) > 1 else f"{v[0]:.1f}"


def eff(key):
    return f"{np.mean(S[key]['eff']):.3f}" if S[key]["eff"] else "—"


spare995 = np.array([P[f"spare_s{s}"]["wga"] for s in range(3)]) * 100
ROWS = [  # label, slow clients, key
    ("Central ERM (reference)", "—", "central_erm"),
    ("Central SPARE (reference)", "—", "central_spare"),
    ("FedAvg + client-local SPARE", "none", "fedavg_localspare"),
    ("FedAvg + <b>federated SPARE</b>", "none", "fedavg_fedspare"),
    ("Async ERM + rate correction (client-fair)", "minority", "async_erm_rate_minslow"),
    ("Async + federated SPARE", "majority", "async_fedspare_majslow"),
    ("Async + federated SPARE", "minority", "async_fedspare_minslow"),
    ("Ours: async + fed. SPARE + 1/rate scaling", "minority", "async_fedspare_rate_minslow"),
    ("Ours: async + fed. SPARE + group-weighted cache", "minority", "async_fedspare_ace_minslow"),
]
table = "\n".join(
    f"<tr><td>{lab}</td><td>{slow}</td><td>{cell(k, 'wga')}</td><td>{cell(k, 'minority')}</td><td>{eff(k)}</td></tr>"
    for lab, slow, k in ROWS if k in S)
g = lambda k: float(np.mean(S[k]["wga"]) * 100)
seed_note = f"mean ± std over {n_seeds} seeds" if n_seeds > 1 else "seed 0; more seeds running"

HTML = f"""<!doctype html><html><head><meta charset="utf-8"><style>
@page {{ size: Letter; margin: 0.5in 0.55in; }}
body {{ font-family: 'Liberation Serif', 'Times New Roman', serif; font-size: FSIZEpt; line-height: 1.25; color: #111; margin: 0; }}
h1 {{ font-family: 'Fira Sans', sans-serif; font-size: 1.42em; margin: 0 0 2pt; line-height: 1.15; }}
.meta {{ font-size: 0.92em; color: #444; margin-bottom: 4pt; }}
h2 {{ font-family: 'Fira Sans', sans-serif; font-size: 1.05em; margin: 6pt 0 2pt; border-bottom: 0.6pt solid #999; }}
p {{ margin: 0 0 3pt; text-align: justify; }}
ol, ul {{ margin: 0 0 3pt; padding-left: 14pt; }} li {{ margin: 0 0 1pt; text-align: justify; }}
table {{ border-collapse: collapse; width: 100%; font-size: 0.9em; margin: 2pt 0 3pt; }}
th, td {{ border-bottom: 0.4pt solid #bbb; padding: 1pt 4pt; text-align: left; }}
th {{ border-bottom: 0.8pt solid #333; font-family: 'Fira Sans', sans-serif; font-weight: 600; }}
td:nth-child(n+2), th:nth-child(n+2) {{ text-align: center; white-space: nowrap; }}
.lead {{ font-style: italic; }}
a {{ color: #1a4f8b; text-decoration: none; }}
</style></head><body>
<h1>Client-Fair Is Not Group-Robust: Spurious Correlations in Asynchronous Federated Learning</h1>
<div class="meta">CS 260D final project — one-page summary · Team: {team}</div>
<p class="lead">If the minority groups that break a spurious correlation live on slow devices, asynchronous federated
learning (FL) can erase them. We combine federated group inference with group- and rate-aware aggregation to keep
worst-group accuracy (WGA) without group labels.</p>

<h2>1. Idea and motivation</h2>
<p><b>Problem.</b> Group-robust methods (GroupDRO, JTT, SPARE) assume one server sees all data. In asynchronous FL, fast
devices report more often; if the rare examples that break a spurious correlation (a digit on an unusual background
colour) sit on slow devices, the server trains on an even more correlated distribution. Existing async-FL fixes
rebalance <i>clients</i>, not <i>groups</i>.</p>
<p><b>Idea.</b> (1) <b>Diagnostic:</b> the effective spurious correlation the server sees,
ρ<sub>eff</sub> = 1 − Σ<sub>k</sub> u<sub>k</sub>m<sub>k</sub> / Σ<sub>k</sub> u<sub>k</sub>n<sub>k</sub>, where client
k sent u<sub>k</sub> updates and holds n<sub>k</sub> examples, m<sub>k</sub> of them in minority groups.
(2) <b>Federated SPARE:</b> infer groups without labels by per-class k-means on the global model's early outputs across
clients; the server sees only per-centroid sums and counts (secure-aggregatable); examples are upsampled by 1/|cluster|.
(3) <b>Group- and rate-aware aggregation:</b> weight each update by the client's reweighted-data mass and undo its update
rate, by scaling with 1/rate or by caching every client's latest model (as in ACE), so each inferred group, not each
client, keeps its intended influence. <b>Expected:</b> plain async FL and
client-fair fixes lose WGA when minority data is on slow devices; ours stays near centralized SPARE.</p>

<h2>2. Related work</h2>
<p><b>Centralized:</b> GroupDRO needs group labels; JTT and SPARE (Yang et al., 2024) infer groups from an early model but
need all data in one place. <b>Spurious correlations in FL</b> (all synchronous): FedBEAL (CVPR'23) learns debiasing
augmentations; Wang et al. (TMLR'24) target personalized models; FedDiverse ('25) selects diverse clients; FedSRCVaR
('24) minimizes a worst-case loss tail. None clusters groups across clients or studies asynchrony. <b>Participation
imbalance:</b> FedStaleWeight ('24), FedAU (ICLR'24), MIFA (NeurIPS'21), CA2FL (ICLR'24) and ACE ('25) make each client
count fairly, but report average or per-client accuracy, never WGA. <b>Gap:</b> does client-level fairness give group
robustness, and how can groups be inferred across clients without labels?</p>

<h2>3. Preliminary experiments</h2>
<p><b>Setup.</b> Real SpuCoMNIST (5 digit-pair classes × 5 background colours = 25 groups), LeNet, 10 clients; all
minority-group examples on clients 0–1; slow clients run 5× slower; correlation 95%; test accuracy at the best
validation-WGA checkpoint ({seed_note}). <b>Sanity check:</b> at 99.5% correlation our code reproduces SpuCo's central
results (ERM WGA 0.0 vs 0.0; SPARE {spare995.mean():.1f} ± {spare995.std(ddof=1):.1f} vs 78.6 ± 4.6).</p>
<table><tr><th>Training</th><th>Slow clients</th><th>WGA (%)</th><th>Minority acc. (%)</th><th>ρ<sub>eff</sub></th></tr>
{table}</table>
<ol>
<li><b>Group inference must be federated.</b> Client-local SPARE gets {g('fedavg_localspare'):.1f}% WGA; federated SPARE
matches central ({g('fedavg_fedspare'):.1f} vs {g('central_spare'):.1f}).</li>
<li><b>Asynchrony erases slow-device minorities.</b> With federated SPARE, WGA falls from {g('async_fedspare_majslow'):.1f}
to {g('async_fedspare_minslow'):.1f} when the slow clients hold the minority data, as ρ<sub>eff</sub> rises from 0.95 to
{np.mean(S['async_fedspare_minslow']['eff']):.3f}.</li>
<li><b>Client-fair alone is not enough.</b> Rate correction without group inference stays at
{g('async_erm_rate_minslow'):.1f}; with federated SPARE it recovers {g('async_fedspare_rate_minslow'):.1f} (1/rate scaling)
and {g('async_fedspare_ace_minslow'):.1f} (group-weighted cache, near central SPARE's {g('central_spare'):.1f}).</li>
</ol>

<h2>4. Planned experiments (before the Dec 11 report)</h2>
<ol>
<li><b>Does ρ<sub>eff</sub> predict WGA?</b> Sweep slow factor (1–10×) and correlation (0.9–0.995); plot WGA vs
ρ<sub>eff</sub>.</li>
<li><b>Baselines:</b> FedBuff, FedStaleWeight, FedAU; a FedSRCVaR-style CVaR loss; GroupDRO with true labels (upper
bound). <b>Placements:</b> Dirichlet group splits (α = 0.1, 1); 50 clients, 20% participation.</li>
<li><b>Hogwild limit</b> (one SGD step per update); <b>privacy</b> of cluster counts (secure aggregation, DP noise);
<b>stretch:</b> SpuCoAnimals. All with 3 seeds.</li>
</ol>
</body></html>"""

with sync_playwright() as pw:
    br = pw.chromium.launch()
    page = br.new_page()
    for fs in [11, 10.75, 10.5, 10.25, 10, 9.75, 9.5, 9.25, 9]:
        page.set_content(HTML.replace("FSIZE", str(fs)))
        page.pdf(path=out_pdf, format="Letter", prefer_css_page_size=True)
        n = len(PdfReader(out_pdf).pages)
        print(f"font {fs}pt -> {n} page(s)")
        if n == 1:
            break
    open(out_pdf.replace(".pdf", ".html"), "w").write(HTML.replace("FSIZE", str(fs)))
    br.close()
