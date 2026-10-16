# Draws the figures used in the feasibility report.
#
#   python3 scripts/make_figures.py        -> Turkish figures in docs/img/
#   python3 scripts/make_figures.py --en   -> English figures in docs/img/en/

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_gen import network as N

EN = "--en" in sys.argv
OUT = ROOT / "docs" / "img" / "en" if EN else ROOT / "docs" / "img"
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "data" / "synthetic" / "seed_42"

# colors (validated categorical palette, light mode)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
BOX_FILL, BOX_EDGE = "#eef3fb", "#9db9e4"

plt.rcParams.update({
    "font.family": "Arial", "font.size": 11, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False,
})


def L(tr_text, en_text):
    # pick the text for the chosen language
    return en_text if EN else tr_text


def tr(x, d=0):
    # number format: 1.234,5 in Turkish, 1,234.5 in English
    s = f"{x:,.{d}f}"
    if EN:
        return s
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def pct(x, d=0):
    # percent sign goes first in Turkish (%54), last in English (54%)
    return tr(x, d) + "%" if EN else "%" + tr(x, d)


def box(ax, x, y, w, h, title, sub="", fill=BOX_FILL, edge=BOX_EDGE, title_size=12, sub_size=10, bold=True):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fill, ec=edge, lw=1.2))
    if sub:
        ax.text(x, y + h * 0.16, title, ha="center", va="center", fontsize=title_size, weight="bold" if bold else "normal")
        ax.text(x, y - h * 0.22, sub, ha="center", va="center", fontsize=sub_size, color=INK2)
    else:
        ax.text(x, y, title, ha="center", va="center", fontsize=title_size, weight="bold" if bold else "normal")


def arrow(ax, x1, y1, x2, y2, color=MUTED, style="-|>", lw=1.4, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14, color=color,
                                 lw=lw, linestyle=ls, connectionstyle=f"arc3,rad={rad}"))


def tr_ticks(axis):
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: tr(v, 0 if float(v).is_integer() else 1)))


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


events = pd.read_csv(DATA / "events.csv")
ships = pd.read_csv(DATA / "shipments.csv")

# 1. dataset structure (hierarchy with counts)
fig, ax = plt.subplots(figsize=(12, 3.2))
ax.set_xlim(0, 12); ax.set_ylim(0, 3.2); ax.axis("off")
levels = [(L("Veri seti", "Dataset"), L("1 adet (3 tekrar)", "1 (3 copies)")), (L("Senaryo", "Scenario"), L("8 adet", "8")),
          (L("Kapanma", "Closure"), tr(len(events))),
          (L("Sevkiyat", "Shipment"), "~" + tr(round(len(ships), -2))), (L("Taşıma seçeneği", "Transport option"), "~" + tr(338000))]
per = L(["her veri seti\n8 senaryo içerir", "~290 kapanma\nher senaryoda", "~16 sevkiyat\nher kapanmada", "9 seçenek\nher sevkiyatta"],
        ["each dataset has\n8 scenarios", "~290 closures\nin each scenario", "~16 shipments\nin each closure", "9 options\nfor each shipment"])
xs = [1.1, 3.6, 6.1, 8.6, 11.0]
for (t, s), x in zip(levels, xs):
    box(ax, x, 1.9, 1.9, 1.1, t, s)
for i in range(4):
    arrow(ax, xs[i] + 0.98, 1.9, xs[i + 1] - 0.98, 1.9)
    ax.text((xs[i] + xs[i + 1]) / 2, 0.85, per[i], ha="center", va="center", fontsize=9.5, color=INK2)
ax.text(6.1, 3.0, L("Veri setinin yapısı: her seviye bir alttakini içeriyor", "Structure of the dataset: each level contains the one below it"), ha="center", fontsize=12, color=INK2)
save(fig, L("fig1_veri_yapisi.png", "fig1_dataset_structure.png"))

# 2. example tree (one real record from the dataset)
fig, ax = plt.subplots(figsize=(12, 6.4))
ax.set_xlim(0, 12); ax.set_ylim(0, 6.4); ax.axis("off")
box(ax, 6, 5.75, 3.6, 0.8, L("Senaryo: Uzun kapanmalar", "Scenario: Long closures"), L("150 kapanmadan biri", "one of 150 closures"))
box(ax, 6, 4.45, 6.0, 0.95, L("Kapanma #1729: pist kazası", "Closure #1729: runway incident"),
    L("Duyurulan süre 90 saat · gerçek süre 48 saat · 19 sevkiyat", "Announced 90 hours · actual 48 hours · 19 shipments"))
arrow(ax, 6, 5.33, 6, 4.95)
shp = [(2.0, L("Uzay parçası", "Space hardware"), L("820 kg · San Antonio\nen fazla 22 saat bekleyebilir", "820 kg · San Antonio\ncan wait up to 22 hours")),
       (6.0, L("Otomotiv parçası", "Auto parts"), L("825 kg · Brownsville\nen fazla 8 saat bekleyebilir", "825 kg · Brownsville\ncan wait up to 8 hours")),
       (10.0, L("Vida", "Fasteners"), L("555 kg · Brownsville\nen fazla 39 saat bekleyebilir", "555 kg · Brownsville\ncan wait up to 39 hours"))]
for x, t, s in shp:
    box(ax, x, 3.0, 3.1, 1.05, t, s, sub_size=9.5)
    arrow(ax, 6 + (x - 6) * 0.25, 3.97, x, 3.55)
ax.text(10.0, 2.25, L("+ 16 sevkiyat daha", "+ 16 more shipments"), ha="center", fontsize=9.5, color=MUTED)
opts = [(0.8, L("Bekle", "Wait"), L("325.000 $", "$325,000"), ORANGE), (2.25, L("Tren", "Rail"), L("317.000 $", "$317,000"), ORANGE),
        (3.7, L("Kamyon + uçak", "Truck + air"), L("4.700 $", "$4,700"), MUTED), (5.15, L("Kamyon", "Truck"), "$650" if EN else "650 $", BLUE)]
for x, t, c, col in opts:
    fill = "#e7f0fb" if col == BLUE else ("#fdeee7" if col == ORANGE else "#f3f3f1")
    box(ax, x, 0.95, 1.38, 0.85, t, c, fill=fill, edge=col, title_size=9.5, sub_size=10)
    arrow(ax, 2.0, 2.45, x, 1.4, lw=1.0)
ax.text(5.15, 0.25, L("en ucuz → önerilen", "cheapest → recommended"), ha="center", fontsize=9.5, color=BLUE, weight="bold")
ax.text(9.4, 1.1, L("Seçeneklerin toplam maliyeti =\nek taşıma ücreti + gecikme cezası.\n\n"
        "Beklemek ve tren, teslimatı çok geciktirdiği için\npahalı; tamamen kamyonla göndermek hem\n"
        "zamanında hem en ucuz seçenek.",
        "Total cost of an option =\nextra transport cost + late delivery penalty.\n\n"
        "Waiting and rail are expensive because\nthey delay the delivery a lot; sending it all\n"
        "by truck is on time and the cheapest."), ha="center", va="center", fontsize=10, color=INK2)
save(fig, L("fig2_ornek_agac.png", "fig2_example_tree.png"))

# 3. transport network graph
fig, ax = plt.subplots(figsize=(11, 7))
pos = {k: (v[3], v[2]) for k, v in N.NODES.items()}
names = {"ELP": L("El Paso (KAPALI)", "El Paso (CLOSED)"), "ABQ": "Albuquerque", "MAF": "Midland", "TUS": "Tucson", "LBB": "Lubbock",
         "PHX": "Phoenix", "STT": L("Santa Teresa\n(tren terminali)", "Santa Teresa\n(rail terminal)"), "BRO": "Brownsville", "IAH": "Houston",
         "SAT": "San Antonio", "DFW": "Dallas"}
for alt in N.ALTERNATE_AIRPORTS:
    for d in N.DESTINATIONS:
        ax.plot([pos[alt][0], pos[d][0]], [pos[alt][1], pos[d][1]], color=BLUE, lw=0.8, alpha=0.25, zorder=1)
for alt in N.ALTERNATE_AIRPORTS:
    ax.plot([pos["ELP"][0], pos[alt][0]], [pos["ELP"][1], pos[alt][1]], color=INK2, lw=1.6, ls="--", zorder=2)
for d in N.DESTINATIONS:
    ax.plot([pos["ELP"][0], pos[d][0]], [pos["ELP"][1], pos[d][1]], color=ORANGE, lw=2.2, zorder=2)
    ax.plot([pos["STT"][0], pos[d][0]], [pos["STT"][1] - 0.25, pos[d][1] - 0.25], color=AQUA, lw=2, ls=":", zorder=2)
for k, (x, y) in pos.items():
    t = N.NODES[k][1]
    col = {"airport_origin": "#e34948", "airport_alternate": BLUE, "rail_terminal": AQUA, "destination": INK}[t]
    ax.scatter(x, y, s=260 if k == "ELP" else 140, color=col, edgecolor=SURFACE, linewidth=2, zorder=5,
               marker="X" if k == "ELP" else "o")
    dy = -0.75 if k in ("STT", "MAF") else 0.42
    ax.text(x, y + dy, names[k], ha="center", fontsize=10.5, weight="bold" if k == "ELP" else "normal", zorder=6)
ax.plot([], [], color=INK2, lw=1.6, ls="--", label=L("Kamyonla alternatif havalimanına", "Truck to an alternate airport"))
ax.plot([], [], color=BLUE, lw=1.5, alpha=0.5, label=L("Alternatif havalimanından uçak", "Flight from the alternate airport"))
ax.plot([], [], color=ORANGE, lw=2.2, label=L("Tamamen kamyon", "Truck all the way"))
ax.plot([], [], color=AQUA, lw=2, ls=":", label=L("Tren (Santa Teresa'dan)", "Rail (from Santa Teresa)"))
ax.legend(loc="lower left", frameon=False, fontsize=10)
ax.set_title(L("Taşıma ağı: El Paso kapandığında kullanılabilecek yollar", "Transport network: routes that can be used when El Paso is closed"), fontsize=13, loc="left", color=INK)
ax.set_xticks([]); ax.set_yticks([])
for sp in ax.spines.values(): sp.set_visible(False)
ax.set_aspect("equal"); ax.set_ylim(25, 36.2)
save(fig, L("fig3_tasima_agi.png", "fig3_transport_network.png"))

# 4. what is inside the dataset
scn_tr = {"mixed_baseline": "Karışık (ana senaryo)", "weather_ground_stops": "Hava kaynaklı",
          "drone_incursions": "Drone / güvenlik", "space_launch_campaign": "Uzay parçası dönemi",
          "maquiladora_peak": "Sınır fabrikaları", "long_closures": "Uzun kapanmalar",
          "critical_cargo_stress_test": "Kritik yük stres testi", "elpaso_2026_replay": "El Paso 2026 tekrarı"}
cause_tr = {"weather_thunderstorm": "Fırtına", "drone_sighting": "Drone", "security_threat": "Güvenlik tehdidi",
            "weather_dust_wind": "Toz fırtınası", "runway_incident": "Pist kazası", "equipment_atc": "Ekipman arızası"}
cargo_tr = {"auto_parts_jit": "Otomotiv parçası (8)", "retail_goods": "Perakende ürün (2)", "electronics": "Elektronik (4)",
            "fasteners": "Vida / bağlantı (1)", "space_hardware": "Uzay parçası (10)", "semiconductor_tools": "Çip ekipmanı (7)",
            "perishables": "Bozulabilir gıda (5)", "medical_supplies": "Tıbbi malzeme (6)"}
if EN:
    scn_tr = {"mixed_baseline": "Mixed (main scenario)", "weather_ground_stops": "Weather",
              "drone_incursions": "Drone / security", "space_launch_campaign": "Space launch period",
              "maquiladora_peak": "Border factories peak", "long_closures": "Long closures",
              "critical_cargo_stress_test": "Critical cargo stress test", "elpaso_2026_replay": "El Paso 2026 replay"}
    cause_tr = {"weather_thunderstorm": "Thunderstorm", "drone_sighting": "Drone", "security_threat": "Security threat",
                "weather_dust_wind": "Dust storm", "runway_incident": "Runway incident", "equipment_atc": "Equipment failure"}
    cargo_tr = {"auto_parts_jit": "Auto parts (8)", "retail_goods": "Retail goods (2)", "electronics": "Electronics (4)",
                "fasteners": "Fasteners (1)", "space_hardware": "Space hardware (10)", "semiconductor_tools": "Chip equipment (7)",
                "perishables": "Perishable food (5)", "medical_supplies": "Medical supplies (6)"}
fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
plt.rcParams.update({"font.size": 13})
panels = [(events["scenario"].map(scn_tr).value_counts(), L("Senaryolara göre kapanma sayısı", "Closures per scenario")),
          (events["cause"].map(cause_tr).value_counts(), L("Kapanma sebepleri", "Causes of closures")),
          (ships["commodity"].map(cargo_tr).value_counts(), L("Yük türleri (kritiklik 1–10)", "Cargo types (criticality 1–10)"))]
for ax, (s, title) in zip(axes, panels):
    s = s.sort_values()
    ax.barh(s.index, s.values, color=BLUE, height=0.62)
    for i, v in enumerate(s.values):
        ax.text(v + s.max() * 0.015, i, tr(v), va="center", fontsize=12, color=INK2)
    ax.set_title(title, fontsize=14, loc="left", color=INK)
    ax.tick_params(labelsize=12.5)
    ax.set_xlim(0, s.max() * 1.22); ax.xaxis.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    tr_ticks(ax.xaxis)
fig.tight_layout(w_pad=3)
save(fig, L("fig4_veri_icerigi.png", "fig4_dataset_content.png"))
plt.rcParams.update({"font.size": 11})

# 5. closure durations
fig, ax = plt.subplots(figsize=(11, 4.4))
bins = np.logspace(np.log10(0.25), np.log10(300), 40)
ax.hist(events["actual_duration_h"], bins=bins, color=BLUE, edgecolor=SURFACE, linewidth=1.5)
ax.set_xscale("log")
ax.set_xticks([0.25, 0.5, 1, 2, 4, 8, 24, 48, 120, 240])
ax.set_xticklabels(L(["15 dk", "30 dk", "1 sa", "2 sa", "4 sa", "8 sa", "1 gün", "2 gün", "5 gün", "10 gün"],
                     ["15 min", "30 min", "1 h", "2 h", "4 h", "8 h", "1 day", "2 days", "5 days", "10 days"]))
top = ax.get_ylim()[1] * 1.3
ax.set_ylim(0, top)
for x, lab in [(0.75, L("Newark 2019\n(~45 dk)", "Newark 2019\n(~45 min)")), (7.4, L("El Paso 2026\n(~7,5 sa)", "El Paso 2026\n(~7.5 h)")),
               (33, L("Gatwick 2018\n(~33 sa)", "Gatwick 2018\n(~33 h)"))]:
    ax.axvline(x, color=ORANGE, lw=2, ls="--")
    ax.text(x * 1.08, top * 0.97, lab, fontsize=10, color=INK, va="top",
            bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec=GRID))
ax.set_xlabel(L("Kapanmanın gerçek süresi (logaritmik eksen)", "Actual closure duration (log scale)"))
ax.set_ylabel(L("Kapanma sayısı", "Number of closures"))
ax.set_title(L("Kapanma süreleri: çoğu kısa, bazıları çok uzun", "Closure durations: most are short, some are very long"), fontsize=13, loc="left", color=INK)
tr_ticks(ax.yaxis)
ax.yaxis.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
save(fig, L("fig5_kapanma_sureleri.png", "fig5_closure_durations.png"))

# 6. experiment design
fig, ax = plt.subplots(figsize=(11, 3.6))
for i, name in enumerate(L(["Veri seti 1", "Veri seti 2 (demo)", "Veri seti 3"], ["Dataset 1", "Dataset 2 (demo)", "Dataset 3"])):
    y = 2 - i
    ax.barh(y, 80, color=BLUE, height=0.55)
    ax.barh(y, 20, left=80.4, color=ORANGE, height=0.55)
    ax.text(40, y, L("Eğitim: 1.840 kapanma (%80)", "Training: 1,840 closures (80%)"), ha="center", va="center", color="white", fontsize=10.5, weight="bold")
    ax.text(90.2, y, L("Test: 461 (%20)", "Test: 461 (20%)"), ha="center", va="center", color="white", fontsize=10, weight="bold")
    ax.text(-1.5, y, name, ha="right", va="center", fontsize=11)
ax.set_xlim(-22, 101); ax.set_ylim(-0.9, 2.6); ax.axis("off")
ax.text(40, -0.75, L("Her veri setinde 21 yöntem denendi → 63 deney · ~476.000 karar değerlendirildi · "
        "test kapanmaları eğitimde hiç kullanılmadı",
        "21 methods were tried on each dataset → 63 experiments · ~476,000 decisions checked · "
        "test closures were never used in training"), ha="center", fontsize=10.5, color=INK2)
save(fig, L("fig6_deney_duzeni.png", "fig6_experiment_design.png"))

# 7. how the system works
fig, ax = plt.subplots(figsize=(12, 3.6))
ax.set_xlim(0, 12); ax.set_ylim(0, 3.6); ax.axis("off")
steps = L([("1. Uyarı", "Havalimanı kapandı"), ("2. Süre tahmini", "Ne kadar sürer?"),
           ("3. Maliyet", "Beklemek mi,\nyönlendirmek mi?"), ("4. Öneri", "Seviye 1 / 2 / 3"),
           ("5. İnsan kararı", "Onayla / değiştir /\nreddet")],
          [("1. Alert", "Airport is closed"), ("2. Duration", "How long will it last?"),
           ("3. Cost", "Wait or\nreroute?"), ("4. Recommendation", "Level 1 / 2 / 3"),
           ("5. Human decision", "Approve / change /\nreject")])
xs = [1.15, 3.55, 5.95, 8.35, 10.8]
for (t, s), x in zip(steps, xs):
    fill = "#fdeee7" if t.startswith("5") else BOX_FILL
    edge = ORANGE if t.startswith("5") else BOX_EDGE
    box(ax, x, 2.2, 2.0, 1.15, t, s, fill=fill, edge=edge, title_size=L(12, 10.5), sub_size=9.5)
for i in range(4):
    arrow(ax, xs[i] + 1.03, 2.2, xs[i + 1] - 1.03, 2.2)
arrow(ax, 8.35, 1.6, 3.55, 1.6, color=BLUE, rad=-0.35, lw=1.6)
ax.text(5.95, 0.35, L("Kapanma sürerse 30 dk, 1, 2, 3 ... saatte tahmin yenilenir ve öneri güncellenir",
          "If the closure goes on, the estimate is renewed at 30 min, 1, 2, 3 ... hours and the recommendation is updated"),
        ha="center", fontsize=10, color=BLUE)
save(fig, L("fig7_sistem_akisi.png", "fig7_system_flow.png"))

# 8. results
summ = pd.read_csv(ROOT / "results" / "benchmark_v2" / "summary_methods.csv")
show = [("adaptive_mix_lognormal_km", L("Kararı yenileyen sistem (seçilen)", "System that renews its decision (chosen)")),
        ("engine_mix_lognormal_km", L("Kararı bir kez veren sistem", "System that decides only once")),
        ("cost_regression", L("En iyi makine öğrenmesi yöntemi", "Best machine learning method")),
        ("gradient_boosting", L("Seviye tahmin eden yöntem", "Method that predicts the level")),
        ("rule_baseline", L("Basit kural", "Simple rule")),
        ("engine_lognormal", L("İlk sürüm", "First version")),
        ("always_reroute_now", L("Hepsini hemen yönlendir", "Reroute everything now"))]
d = summ.set_index("method")
vals = [d.loc[m, "total_cost_musd"] for m, _ in show]
errs = [d.loc[m, "total_cost_musd_std"] for m, _ in show]
fig, ax = plt.subplots(figsize=(11, 4.8))
y = np.arange(len(show))[::-1]
cols = [BLUE if m == "adaptive_mix_lognormal_km" else ("#bdbcb6" if m != "rule_baseline" else ORANGE) for m, _ in show]
ax.barh(y, vals, color=cols, height=0.6, xerr=errs, error_kw={"ecolor": INK2, "capsize": 3, "lw": 1})
for yi, v, e in zip(y, vals, errs):
    ax.text(v + e + 0.25, yi, L(tr(v, 1) + " M$", "$" + tr(v, 1) + "M"), va="center", fontsize=10, color=INK)
best = d.loc["hindsight_best", "total_cost_musd"]
ax.axvline(best, color=INK2, ls="--", lw=1.4)
ax.text(best + 0.15, -0.75, L("ulaşılabilecek en iyi: " + tr(best, 1) + " M$", "best possible: $" + tr(best, 1) + "M"), fontsize=9.5, color=INK2, va="center")
ax.set_ylim(-1.1, len(show) - 0.4)
ax.set_yticks(y); ax.set_yticklabels([n for _, n in show]); ax.tick_params(axis="y", length=0)
ax.set_xlabel(L("Test grubundaki toplam maliyet (milyon $, 3 veri seti ortalaması; çizgi = veri setleri arası fark)",
                 "Total cost in the test group (million $, mean of 3 datasets; line = spread between datasets)"))
ax.set_title(L("Hangi yöntem daha ucuz? (düşük olan daha iyi)", "Which method is cheaper? (lower is better)"), fontsize=13, loc="left", color=INK)
ax.xaxis.grid(color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_xlim(0, max(vals) * 1.35)
tr_ticks(ax.xaxis)
save(fig, L("fig8_sonuclar.png", "fig8_results.png"))

# 9. results per dataset
bys = pd.read_csv(ROOT / "results" / "benchmark_v2" / "methods_by_seed.csv")
seeds = [7, 42, 2026]
series = [("adaptive_mix_lognormal_km", L("Seçilen yöntem", "Chosen method"), BLUE),
          ("engine_lognormal", L("İlk sürüm", "First version"), ORANGE),
          ("rule_baseline", L("Basit kural", "Simple rule"), "#9d9c96")]
fig, ax = plt.subplots(figsize=(10, 4.4))
w = 0.26
for j, (m, lab, col) in enumerate(series):
    v = [bys[(bys.method == m) & (bys.seed == s)]["total_cost_musd"].iloc[0] for s in seeds]
    xs_ = np.arange(3) + (j - 1) * (w + 0.02)
    ax.bar(xs_, v, width=w, color=col, label=lab)
    for x, vv in zip(xs_, v):
        ax.text(x, vv + 0.3, tr(vv, 1), ha="center", fontsize=9.5, color=INK)
ax.set_xticks(range(3))
ax.set_xticklabels(L(["Veri seti 1", "Veri seti 2 (demo)", "Veri seti 3"], ["Dataset 1", "Dataset 2 (demo)", "Dataset 3"]))
ax.set_ylabel(L("Toplam maliyet (milyon $)", "Total cost (million $)"))
ax.set_title(L("Seçilen yöntem her veri setinde tutarlı; ilk sürüm iki veri setinde çöktü",
               "The chosen method is stable on every dataset; the first version failed on two"), fontsize=12.5, loc="left", color=INK)
ax.legend(frameon=False, ncol=3, loc="upper right")
ax.yaxis.grid(color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_ylim(0, 22)
tr_ticks(ax.yaxis)
save(fig, L("fig9_veri_setlerine_gore.png", "fig9_results_by_dataset.png"))

# 10. how sure are we? (bootstrap + closure-by-closure)
VAL = ROOT / "results" / "validation"
boot = pd.read_csv(VAL / "bootstrap_samples.csv")
per = pd.read_csv(VAL / "cost_per_test_closure.csv")
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.4, 1]})
ax = axes[0]
sv = 100 * boot["saving_vs_rule"]
ax.hist(sv, bins=40, color=BLUE, edgecolor=SURFACE, linewidth=1)
lo, hi = np.quantile(sv, [0.025, 0.975])
for x in (lo, hi):
    ax.axvline(x, color=ORANGE, ls="--", lw=2)
ax.text(lo, ax.get_ylim()[1] * 0.95, " " + pct(lo, 1), color=INK, fontsize=10.5, va="top")
ax.text(hi, ax.get_ylim()[1] * 0.95, " " + pct(hi, 1), color=INK, fontsize=10.5, va="top")
ax.set_xlabel(L("Basit kurala göre tasarruf (%)", "Saving compared with the simple rule (%)"))
ax.set_ylabel(L("Tekrar sayısı", "Number of resamples"))
ax.set_title(L("2.000 tekrarda tasarruf: hep sıfırın üstünde", "Saving in 2,000 resamples: always above zero"), fontsize=12.5, loc="left", color=INK)
ax.yaxis.grid(color=GRID, lw=0.6); ax.set_axisbelow(True); tr_ticks(ax.xaxis); tr_ticks(ax.yaxis)
ax = axes[1]
d_ = per["chosen"] - per["rule"]
parts = [((d_ < -1).mean(), L("Daha ucuz", "Cheaper"), BLUE), ((d_.abs() <= 1).mean(), L("Aynı", "Same"), "#bdbcb6"),
         ((d_ > 1).mean(), L("Daha pahalı", "More expensive"), ORANGE)]
left = 0
for share, lab, col in parts:
    ax.barh(0, 100 * share, left=left, color=col, height=0.5)
    if share > 0.10:
        ax.text(left + 50 * share, 0, f"{lab}\n{pct(100 * share, 0)}", ha="center", va="center", color="white" if col != "#bdbcb6" else INK, fontsize=11, weight="bold")
    left += 100 * share + 0.4
ax.text(100, -0.45, f"{parts[2][1]}: {pct(100 * parts[2][0], 1)}", ha="right", fontsize=10, color=INK2)
ax.set_xlim(0, 101); ax.set_ylim(-0.6, 0.6); ax.axis("off")
ax.set_title(L(f"{tr(len(per))} test kapanmasında seçilen yöntem\nbasit kurala göre…",
                f"In {tr(len(per))} test closures the chosen method,\ncompared with the simple rule, was…"), fontsize=12.5, loc="left", color=INK)
fig.tight_layout(w_pad=3)
save(fig, L("fig10_dogrulama.png", "fig10_validation.png"))

# 11. feasibility score
crit = [(L("Teknik uygulanabilirlik", "Technical viability"), 20, 71),
        (L("Veri bulunabilirliği ve kalitesi", "Data availability and quality"), 20, 45),
        (L("Hesaplama kaynakları", "Computational resources"), 10, 70),
        (L("Kurumun hazır olması", "Organizational readiness"), 10, 55),
        (L("Yapay zekâ / geleneksel çözüm", "AI vs traditional solution"), 15, 96),
        (L("Getiri (ROI)", "Return on investment (ROI)"), 10, 90),
        (L("Başarı ölçütleri ve istekler", "Success criteria and requests"), 15, 73)]
fig, ax = plt.subplots(figsize=(11, 4.8))
y = np.arange(len(crit))[::-1]
for yi, (name, w, sc) in zip(y, crit):
    ax.barh(yi, 100, color="#efeeea", height=0.55)
    ax.barh(yi, sc, color=BLUE if sc >= 70 else (ORANGE if sc < 50 else "#7aa7e3"), height=0.55)
    ax.text(sc - 1.5, yi, f"{sc}/100", va="center", ha="right", fontsize=10.5, color="white", weight="bold")
    ax.text(101.5, yi, L(f"ağırlık %{w}", f"weight {w}%"), va="center", fontsize=10, color=INK2)
total = sum(w * sc for _, w, sc in crit) / 100
ax.set_yticks(y); ax.set_yticklabels([c[0] for c in crit]); ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 118); ax.set_xticks([])
for sp in ["bottom", "left"]:
    ax.spines[sp].set_visible(False)
ax.set_title(L("PMI CPMAI fizibilite boyutlarına göre puan: ", "Score by PMI CPMAI feasibility dimensions: ") + pct(total, 1), fontsize=13, loc="left", color=INK)
save(fig, L("fig11_fizibilite_puani.png", "fig11_feasibility_score.png"))
