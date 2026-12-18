"""Tạo hình và các đoạn bảng LaTeX từ các CSV kết quả của dự án (không nhập số tay)."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "outputs" / "tables"   # chạy từ thư mục bao-cao-role-b
OUT = HERE
(OUT / "figures").mkdir(exist_ok=True)
(OUT / "tables").mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY = "#2F5D8C", "#C8642B", "#8A8F98"


def vi(x, nd=2):
    """Số thập phân kiểu Việt Nam (dấu phẩy)."""
    return f"{x:.{nd}f}".replace(".", ",")


def vi_int(n):
    return f"{int(n):,}".replace(",", ".")


def read(name):
    return pd.read_csv(SRC / name, encoding="utf-8-sig")


# ---------- Hình 1: phân bố lớp (log) ----------
unsw = read("unsw_class_distribution.csv").sort_values("count")
bot = read("botiot_class_distribution.csv").sort_values("count")
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.2))
for a, df, t, c in [(ax[0], unsw, "UNSW-NB15 (10 lớp)", BLUE), (ax[1], bot, "BoT-IoT (5 lớp)", ORANGE)]:
    a.barh(df.Attack, df["count"], color=c)
    a.set_xscale("log")
    a.set_title(t, fontsize=9.5)
    a.set_xlabel("Số luồng (thang log)")
    for y, v in enumerate(df["count"]):
        a.text(v * 1.12, y, vi_int(v), va="center", fontsize=7)
    a.set_xlim(df["count"].min() / 2, df["count"].max() * 14)
fig.tight_layout()
fig.savefig(OUT / "figures/class_distribution.pdf")
plt.close(fig)

# ---------- Hình 2: CV top-K ----------
cv = read("botiot_topk_cv_results.csv")
fig, ax = plt.subplots(figsize=(4.6, 3.0))
ax.errorbar(cv.top_k, cv.macro_f1_mean, yerr=cv.macro_f1_std, marker="o", color=BLUE,
            capsize=3, label="Macro-F1")
ax.errorbar(cv.top_k, cv.theft_f1_mean, yerr=cv.theft_f1_std, marker="s", color=ORANGE,
            capsize=3, label="F1 lớp Theft")
ax.set_xticks(cv.top_k)
ax.set_xlabel("Số đặc trưng $K$")
ax.set_ylabel("Điểm (trung bình $\\pm$ SD, 5 fold)")
ax.set_ylim(0.55, 1.02)
ax.legend(frameon=False, loc="lower right")
ax.grid(axis="y", alpha=.25)
fig.tight_layout()
fig.savefig(OUT / "figures/topk_cv.pdf")
plt.close(fig)

# ---------- Hình 3: heatmap recall theo lớp và epsilon ----------
rob = read("unsw_shap_guided_robustness_per_class.csv")
order = ["Benign", "Exploits", "Fuzzers", "Generic", "Reconnaissance", "Shellcode",
         "Analysis", "Worms", "DoS", "Backdoor"]
piv = rob.pivot(index="class", columns="epsilon", values="recall").loc[order]
fig, ax = plt.subplots(figsize=(4.8, 3.6))
im = ax.imshow(piv.values * 100, cmap="Blues", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(4))
ax.set_xticklabels(["0\n(sạch)", "0,01", "0,05", "0,10"])
ax.set_yticks(range(len(order)))
ax.set_yticklabels(order)
ax.set_xlabel("Mức nhiễu $\\varepsilon$")
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        v = piv.values[i, j] * 100
        ax.text(j, i, vi(v, 1), ha="center", va="center", fontsize=7.5,
                color="white" if v > 55 else "black")
cb = fig.colorbar(im, ax=ax, fraction=.046, pad=.03)
cb.set_label("Recall (%)")
for s in ax.spines.values():
    s.set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "figures/robust_recall_heatmap.pdf")
plt.close(fig)

# ---------- Bảng: top-20 SHAP BoT-IoT + vị trí trong UNSW ----------
bs = read("botiot_shap_feature_ranking.csv").reset_index(drop=True)
us = read("unsw_shap_feature_ranking.csv")
unsw_rank = {f: i + 1 for i, f in enumerate(us.iloc[:, 0])}
rows = []
for i in range(20):
    f, v = bs.feature[i], bs.mean_abs_shap[i]
    ur = unsw_rank.get(f)
    mark = f"{ur}" if ur is not None and ur <= 20 else ("--" if ur is None else f"{ur}$^{{*}}$")
    rows.append(f"{i+1} & \\texttt{{{f.replace('_', chr(92)+'_')}}} & {vi(v,4)} & {mark} \\\\")
(OUT / "tables/top20_botiot.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
n_overlap = sum(1 for i in range(20) if unsw_rank.get(bs.feature[i], 99) <= 20)
print("overlap top20 =", n_overlap)

# ---------- Bảng: robustness theo lớp ----------
f1 = rob.pivot(index="class", columns="epsilon", values="f1").loc[order]
rc = rob.pivot(index="class", columns="epsilon", values="recall").loc[order]
sup = rob[rob.epsilon == 0].set_index("class").support
lines = []
for c in order:
    lines.append(f"{c} & {vi_int(sup[c])} & " + " & ".join(vi(f1.loc[c, e], 3) for e in f1.columns) +
                 " & " + " & ".join(vi(rc.loc[c, e] * 100, 1) for e in rc.columns) + " \\\\")
(OUT / "tables/robust_per_class.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------- Suy ra số tấn công bị đoán thành Benign từ F1 và Recall của lớp Benign ----------
ben = rob[rob["class"] == "Benign"].set_index("epsilon")
N_BEN = int(ben.support.iloc[0])
N_ALL = int(rob[rob.epsilon == 0].support.sum())
N_ATT = N_ALL - N_BEN
rows = []
for e, r in ben.iterrows():
    R, F = r.recall, r.f1
    P = F * R / (2 * R - F)
    tp = R * N_BEN
    pred = tp / P
    fn = pred - tp
    rows.append(f"{vi(e, 2)} & {vi(P*100, 2)} & {vi_int(round(fn))} & {vi(100*fn/N_ATT, 1)} \\\\")
    print(e, round(P, 4), round(fn), round(100 * fn / N_ATT, 2))
(OUT / "tables/benign_leak.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
print("N_ATT", N_ATT, "N_ALL", N_ALL)

# ---------- Bảng: lấy mẫu UNSW ----------
plan = read("unsw_adaptive_sampling_plan.csv").set_index("Attack")
act = read("unsw_adaptive_sample_counts.csv").set_index("Attack").actual_sample
order_u = list(read("unsw_class_distribution.csv").Attack)  # giảm dần theo số dòng
lines = []
for c in order_u:
    full = int(plan.loc[c, "count_full"]); a = int(act[c])
    lines.append(f"{c} & {vi_int(full)} & {vi_int(a)} & {vi(100*a/full, 2)} \\\\")
tot_full = int(plan.count_full.sum()); tot_a = int(act.sum())
lines.append("\\midrule")
lines.append(f"Tổng & {vi_int(tot_full)} & {vi_int(tot_a)} & {vi(100*tot_a/tot_full, 2)} \\\\")
(OUT / "tables/unsw_sampling.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
att = tot_a - int(act["Benign"])
print("UNSW tổng", tot_full, tot_a, "attack sau lấy mẫu", att, round(100*att/tot_a, 3))

# ---------- Bảng: kết quả sạch theo lớp (model Phong, UNSW validation) ----------
cl = read("unsw_fgsm_clean_per_class.csv").rename(columns={"Unnamed: 0": "cls"}).set_index("cls")
lines = []
for c in order:
    r = cl.loc[c]
    lines.append(f"{c} & {vi_int(r.support)} & {vi(r.precision*100,1)} & {vi(r.recall*100,1)} & {vi(r['f1-score'],3)} \\\\")
lines.append("\\midrule")
m = cl.loc["macro avg"]
lines.append(f"Macro trung bình & {vi_int(m.support)} & {vi(m.precision*100,1)} & {vi(m.recall*100,1)} & {vi(m['f1-score'],4)} \\\\")
(OUT / "tables/clean_per_class.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("acc", cl.loc["accuracy", "f1-score"])

# ---------- Bảng: đánh giá chéo miền ----------
cd = read("unsw_cross_dataset_binary_comparison.csv").set_index("Evaluation dataset")
l1, l2 = [], []
for n, r in cd.iterrows():
    l1.append(f"{n} & {vi_int(r.N)} & {vi(r['Attack prevalence']*100,2)} & {vi(r.Accuracy*100,2)} & "
              f"{vi(r.Precision*100,2)} & {vi(r.Recall*100,2)} & {vi(r.F1*100,2)} & {vi(r['Average Precision (AP)']*100,2)} \\\\")
    fpr = r.FP / (r.FP + r.TN)
    l2.append(f"{n} & {vi_int(r.TN)} & {vi_int(r.FP)} & {vi_int(r.FN)} & {vi_int(r.TP)} & {vi(fpr*100,2)} & {vi(r.FN/(r.FN+r.TP)*100,2)} \\\\")
(OUT / "tables/cross_metrics.tex").write_text("\n".join(l1) + "\n", encoding="utf-8")
(OUT / "tables/cross_confusion.tex").write_text("\n".join(l2) + "\n", encoding="utf-8")
print(cd[["Attack prevalence","Accuracy"]])

# ---------- DP (notebook 08, commit da5e98f) ----------
dpf = HERE / "unsw_dp_lr_utility_da5e98f.csv"   # git show da5e98f:outputs/tables/unsw_dp_lr_utility.csv
if dpf.exists():
    dp = pd.read_csv(dpf, encoding="utf-8-sig")
    base = dp[dp.model == "LR thường"].iloc[0]
    d = dp[dp.model == "DP-LR"].sort_values("epsilon")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for a, m, t in [(ax[0], "f1", "$F_1$ tại ngưỡng 0,5"), (ax[1], "recall", "Recall lớp Attack")]:
        a.plot(d.epsilon, d[m], marker="o", color=BLUE, label="DP-LR")
        a.axhline(base[m], color=GREY, ls="--", label="LR thường (không DP)")
        a.set_xscale("log")
        a.set_xticks(d.epsilon)
        a.set_xticklabels([str(e).replace(".", ",") for e in d.epsilon])
        a.set_xlabel("$\\varepsilon$ (nhỏ hơn = bảo vệ mạnh hơn)")
        a.set_ylim(0.985, 1.0005)
        a.set_title(t, fontsize=9.5)
        a.grid(alpha=.25)
    ax[0].legend(frameon=False, loc="lower right", fontsize=8)
    ax[0].set_ylabel("Giá trị (trục dọc bắt đầu từ 0,985)")
    fig.tight_layout()
    fig.savefig(OUT / "figures/dp_privacy_utility.pdf")
    plt.close(fig)
    rows = []
    NA = 7887
    for _, r in dp.iterrows():
        eps = "--" if pd.isna(r.epsilon) else vi(r.epsilon, 1)
        rows.append(f"{r.model} & {eps} & {vi(r.accuracy,4)} & {vi(r.precision,4)} & {vi(r.recall,4)} & "
                    f"{vi(r.f1,4)} & {vi(r.pr_auc,4)} & {vi_int(r.so_du_doan_khac_baseline)} \\\\")
    (OUT / "tables/dp_lr.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    rows = []
    for _, r in dp.iterrows():
        tp = round(r.recall * NA); fn = NA - tp; fp = round(tp * (1 / r.precision - 1))
        eps = "--" if pd.isna(r.epsilon) else vi(r.epsilon, 1)
        rows.append(f"{r.model} & {eps} & {vi_int(tp)} & {vi_int(fn)} & {vi_int(fp)} \\\\")
    (OUT / "tables/dp_counts.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

# ---------- SHAP toàn cục (notebook 05) ----------
g = read("unsw_shap_global_optuna.csv")
g = g.rename(columns={g.columns[0]: "feature"}).sort_values("TONG_THE", ascending=False).head(10).iloc[::-1]
fig, ax = plt.subplots(figsize=(6.4, 3.3))
ax.barh([f.replace("_", "\u200b_") for f in g.feature], g.TONG_THE, color=BLUE)
ax.set_xlabel("Trung bình $|$SHAP$|$ trên mẫu và trên 10 lớp")
ax.grid(axis="x", alpha=.25)
for i, v in enumerate(g.TONG_THE):
    ax.text(v + .03, i, vi(v, 2), va="center", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "figures/shap_global_top10.pdf")
plt.close(fig)

# ---------- Giám sát trôi dữ liệu (09b) ----------
DR = HERE.parent / "outputs" / "drift_refinement"
sc = pd.read_csv(DR / "tables/unsw_drift_scenario_summary.csv")
lt = pd.read_csv(DR / "confirmation/unsw_drift_light_shift_report.csv")
labels = ["Gốc", "+0,15", "0", "+0,01", "+0,03", "+0,05"]
o = sc[sc.scenario == "original"].iloc[0]; s = sc[sc.scenario == "synthetic_shift"].iloc[0]
ks = [o.ks_alerts, s.ks_alerts] + list(lt.ks_alerts)
sh = [o.shap_alerts, s.shap_alerts] + list(lt.shap_alerts)
f1 = [o.mean_batch_macro_f1, s.mean_batch_macro_f1] + list(lt.mean_batch_macro_f1)
import numpy as np
x = np.arange(len(labels)); w = .36
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.2), gridspec_kw={"width_ratios": [1.25, 1]})
ax[0].bar(x - w/2, ks, w, color=BLUE, label="KS + Holm")
ax[0].bar(x + w/2, sh, w, color=ORANGE, label="Phương sai SHAP")
ax[1].plot(x, f1, marker="o", color=GREY)
for a_ in ax:
    a_.set_xticks(x); a_.set_xticklabels(labels, fontsize=8)
    a_.axvline(1.5, color="#bbb", lw=.8, ls=":")
    a_.set_xlabel("Biên độ dịch chuyển", fontsize=8.5)
ax[0].set_ylim(0, 7.4); ax[0].set_yticks(range(0, 7)); ax[0].set_ylabel("Số batch bị cảnh báo (tối đa 6)")
ax[0].legend(frameon=False, fontsize=7.5, loc="upper right", ncol=1, bbox_to_anchor=(1.0, 1.02))
ax[1].set_ylabel("Macro-F1 trung bình theo batch"); ax[1].set_ylim(0, 0.7)
for a_, ytxt in [(ax[0], -0.27), (ax[1], -0.27)]:
    a_.text(.5, ytxt, "batch giám sát (09b)", transform=a_.get_xaxis_transform(), ha="center", fontsize=7, color="#555")
    a_.text(3.5, ytxt, "batch mới", transform=a_.get_xaxis_transform(), ha="center", fontsize=7, color="#555")
    a_.grid(alpha=.25)
fig.tight_layout()
fig.savefig(OUT / "figures/drift_detection.pdf", bbox_inches="tight")
plt.close(fig)
print(sc, lt, sep="\n")
