"""Unified supplementary experiments for the EHC-MA/PVK manuscript.

Entry points:
  - run_generalization
  - run_shap_windows
  - run_partner_ranking
  - run_msec_repeat
  - run_all
"""
from __future__ import annotations

import itertools
import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pickle
import re
import shutil
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from scipy.interpolate import PchipInterpolator
from sklearn.model_selection import GroupKFold, KFold, train_test_split

# Constants & Paths
PROJECT_ROOT = Path(__file__).resolve().parent
EXP_DIR = PROJECT_ROOT / "experiments"

# Configuration
RUN_ONLY = "all"          # all | generalization | mechanism | ranking | msec
RUN_MSEC = True           # True runs paid MSEC repeats (needs API env vars)
VERBOSE_TABLES = False
DIR_GENERALIZATION = "generalization"
DIR_MECHANISM = "mechanism"
DIR_RANKING = "ranking"
DIR_MSEC = "msec"
DIRS = (DIR_GENERALIZATION, DIR_MECHANISM, DIR_RANKING, DIR_MSEC)
_SUB = DIR_GENERALIZATION


def _sub(name: str) -> Path:
    """Create and return one of the four per-figure output folders."""
    if name not in DIRS:
        raise ValueError(f"unknown output folder {name!r}; expected one of {DIRS}")
    path = EXP_DIR / name
    path.mkdir(parents=True, exist_ok=True)
    return path

ML_INPUTS_CSV = PROJECT_ROOT / "ml_inputs.csv"
EXP_DATA_CSV = PROJECT_ROOT / "exp_data.csv"
SMILES_CSV = PROJECT_ROOT / "smiles.csv"
MOL_PROP_CSV = PROJECT_ROOT / "mol_calc" / "mol_prop.csv"
ACIN_WEIGHTS_CSV = PROJECT_ROOT / "acin_weights.csv"

# ---- model configuration -------------------------------------------------
ML_MODELS_DIR = PROJECT_ROOT / "ml_models"
CATBOOST_ALGO = "CatBoostRegressor"
CATBOOST_MODEL = "CatBoostRegressor_Random_0.75_42"
CATBOOST_PKL = ML_MODELS_DIR / f"{CATBOOST_MODEL}.pkl"

# ---- experiment configuration --------------------------------------------
RANDOM_STATE = 42
CV_SEEDS = [42, 7, 2024]
N_BOOT_MODEL = 500          # cluster bootstrap
N_BOOT_HOMOTYPIC = 3000     # composition bootstrap
BOOT_SEED_MODEL = 11
BOOT_SEED_HOMOTYPIC = 5

CHAMPION = dict(pce=24.73, pred=22.38)

# MSEC repeatability knobs
MSEC_RUNS_CONSTRAINED = 10
MSEC_DESCRIPTOR_TOP_N = 20
MSEC_DEPS_DPI = 50
MSEC_FITTING_MODEL = "gam"
MSEC_TRAIN_SIZE = 0.75
MSEC_SUBSTRUCTURES = 100
MSEC_TEMPERATURE = 0.0
CARBAZOLE_SMARTS = ("c1ccc2c(c1)[nX3]c1ccccc12",)
ARYL_S_SMARTS = ("[S;X2]", "[S;X1]-[c]")
ARENE_SMARTS = ("c1ccccc1",)
TETRA_SMARTS = ("[C;X4;H0]",)

# design windows
WINDOWS_CORE = {
    "HBA_total > 9": lambda d: d.HBA_total > 9,
    "HeteroSym = 1": lambda d: d.HeteroSym == 1,
    "HOMO_avg -5.30..-5.15": lambda d: (d.HOMO_avg >= -5.30) & (d.HOMO_avg <= -5.15),
    "Vol_ratio 1.30..1.50": lambda d: (d.Vol_ratio >= 1.30) & (d.Vol_ratio <= 1.50),
}

WINDOWS_EXTRA = {
    "TPSA_avg 60..68": lambda d: (d.TPSA_avg >= 60) & (d.TPSA_avg <= 68),
    "sp2_total 50..65": lambda d: (d.sp2_total >= 50) & (d.sp2_total <= 65),
    "Rho_avg > 1.38": lambda d: d.Rho_avg > 1.38,
}

# target composition used for the candidate-pair ranking (3:2, 1.67 eV, MACl = 1)
TARGET = dict(bandgap=1.67, ratio=0.6, macl=1)
FOUR_PABCZ_HOMO = -4.82329          # locates the 4PABCz row in mol_prop.csv

# out-of-fold SHAP bins
SHAP_SPEC = {
    "HBA_total": dict(edges=[4, 6, 8, 9, 12, 15, 17], window=(3, 5),
                      groups={"HBA < 9": (0, 3, -1), "HBA >= 9": (3, 5, +1)},
                      xlabel="HBA_total bin centre"),
    "HOMO_avg": dict(edges=[-8.2, -6.0, -5.6, -5.3, -5.15, -4.9, -4.5],
                     window=(3, 4),
                     groups={"HOMO < -5.6": (0, 2, -1),
                             "HOMO -5.30..-5.15": (3, 4, +1)},
                     xlabel="HOMO_avg bin (eV)"),
    "Vol_ratio": dict(edges=[0.4, 0.7, 1.0, 1.3, 1.5, 2.0, 5.1], window=(3, 4),
                      groups={"ratio < 1.0": (0, 2, -1),
                              "ratio 1.3-1.5": (3, 4, +1)},
                      xlabel="Vol_ratio bin centre"),
    "HeteroSym": dict(edges=[0.0, 0.5, 1.5], window=(1, 2),
                       groups={"HeteroSym = 0": (0, 1, -1),
                               "HeteroSym = 1": (1, 2, +1)},
                       xlabel="HeteroSym"),
}

# bandgap ranges
SINGLE_PCE = {"4PABCz": 23.50, "MeS-PhPACz": 23.15}   # single-component champions

HOMOTYPIC_RANGES = [
    ("\u22641.68 eV", 0.0, 1.69),
    ("1.74\u20131.76 eV", 1.69, 1.765),
    ("\u22651.77 eV", 1.765, 10.0),
]

# MSEC input paths
MSEC_SUB_DIR = PROJECT_ROOT / "plots" / "substructures"

# plotting
BLUE = "#2B5C8A"
RED = "#B03A2E"
CV_ORDER = ["random-5fold", "composition-grouped-5fold",
            "pair-grouped-5fold", "leave-one-molecule-out"]
CV_LABELS = ["Random-split", "Composition-grouped", "Pair-grouped",
             "Leave-one-molecule-out"]
CV_COLOURS = ["#B9C6D6", "#7FA3C8", "#4F81BD", "#1B3A57"]
FONT_SCALE = 1.18
TOLERANCE_MARKS = (1.0, 1.5, 2.0)


# I/O helpers
def _write_csv(df: pd.DataFrame, name: str) -> Path:
    """Write one table into the current experiment folder."""
    path = _sub(_SUB) / name
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  csv  -> {path.name}")
    return path


def _fmt_seconds(t0: float) -> str:
    return f"{time.time() - t0:.0f}s"


def _preview(df: pd.DataFrame, label: str) -> None:
    if VERBOSE_TABLES or len(df) <= 8:
        print(df.to_string(index=False))
    else:
        print(f"  {label}: {len(df)} rows x {df.shape[1]} columns")


def _section(title: str) -> None:
    print(f"\n[{title}]")


def _done(label: str, t0: float) -> None:
    print(f"  {label} done in {_fmt_seconds(t0)}")


def _summary_block(title: str, values: dict) -> None:
    print(f"\n  {title}")
    for key, value in values.items():
        print(f"    {key:<26}{value}")


# Data helpers
def load_tables():
    """Return (features_with_PCE, device_table, feature_names), row-aligned."""
    X = pd.read_csv(ML_INPUTS_CSV)
    exp = pd.read_csv(EXP_DATA_CSV)
    if len(X) != len(exp):
        raise ValueError(f"row mismatch: ml_inputs {len(X)} vs exp_data {len(exp)}")
    feats = [c for c in X.columns if c != "PCE"]
    return X, exp, feats


def _resolve_catboost() -> Path:
    """Path of the configured CatBoost model."""
    return CATBOOST_PKL


def _msec_shap_csv() -> Path:
    """SHAP cache path of the configured CatBoost model."""
    return (PROJECT_ROOT / "plots" / "shap_values"
            / f"{_resolve_catboost().stem}_shap_values.csv")


def load_model():
    with open(_resolve_catboost(), "rb") as fh:
        return pickle.load(fh)


def composition_key(X: pd.DataFrame, feats) -> np.ndarray:
    """Identical 35-D vector <=> identical composition (molecules, ratio, Eg, additive).

    Replicate devices of one composition share this key; their PCE differ.
    """
    return X[feats].round(10).astype(str).agg("|".join, axis=1).to_numpy()


def pair_key(exp: pd.DataFrame) -> np.ndarray:
    """Unordered molecule-pair key per row."""
    out = []
    for a, b in zip(exp["SAM_1"].astype(str), exp["SAM_2"].astype(str)):
        out.append(a + "||" + b if a <= b else b + "||" + a)
    return np.array(out)


# Model, metrics, bootstrap
def catboost(**kw):
    from catboost import CatBoostRegressor
    params = dict(iterations=800, learning_rate=0.05, depth=6,
                  loss_function="RMSE", random_seed=RANDOM_STATE,
                  verbose=0, allow_writing_files=False)
    params.update(kw)
    return CatBoostRegressor(**params)


def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    abs_err = np.abs(y - p)
    return dict(R2=1 - ss_res / ss_tot,
                MAE=float(np.mean(abs_err)),
                RMSE=float(np.sqrt(np.mean((y - p) ** 2))),
                within_1pp=float(np.mean(abs_err <= 1.0)),
                within_1_5pp=float(np.mean(abs_err <= 1.5)),
                within_2pp=float(np.mean(abs_err <= 2.0)))


def cluster_bootstrap(y, p, groups, n_boot: int = N_BOOT_MODEL,
                      seed: int = BOOT_SEED_MODEL) -> dict:
    """Bootstrap whole clusters (compositions), because devices within a
    composition are not independent.
    """
    rng = np.random.default_rng(seed)
    y, p, groups = np.asarray(y, float), np.asarray(p, float), np.asarray(groups)
    uniq = np.unique(groups)
    idx_by_group = {g: np.where(groups == g)[0] for g in uniq}
    r2s, maes = [], []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_group[g] for g in pick])
        m = metrics(y[idx], p[idx])
        r2s.append(m["R2"])
        maes.append(m["MAE"])
    r_lo, r_hi = np.percentile(r2s, [2.5, 97.5])
    m_lo, m_hi = np.percentile(maes, [2.5, 97.5])
    return dict(R2_lo=float(r_lo), R2_hi=float(r_hi),
                MAE_lo=float(m_lo), MAE_hi=float(m_hi))


def oof_predictions(X, y, splits, seed: int = RANDOM_STATE) -> np.ndarray:
    """Pooled out-of-fold predictions for an iterable of (train_idx, test_idx)."""
    total = np.zeros(len(y))
    count = np.zeros(len(y))
    for tr, te in splits:
        if len(tr) < 50 or len(te) == 0:
            continue
        m = catboost(random_seed=seed)
        m.fit(X[tr], y[tr])
        total[te] += m.predict(X[te])
        count[te] += 1
    pred = np.full(len(y), np.nan)
    seen = count > 0
    pred[seen] = total[seen] / count[seen]
    return pred


# Pair-descriptor construction (used by the anchor check and pair ranking)
AVG = ["HOMO", "LUMO", "Dipole", "ESP_max", "ESP_min", "MPI", "Vol", "Rho",
       "MW", "LogP", "TPSA", "FCsp3"]
SUM = {"HBA": "HBA", "HBD": "HBD", "Num_AR": "AR", "Num_RB": "RB",
       "Num_sp": "sp", "Num_sp2": "sp2", "Num_sp3": "sp3",
       "Num_HA": "HA", "Num_SC": "SC"}
DIFF = (("HOMO", "HOMO_diff"), ("LUMO", "LUMO_diff"),
        ("LogP", "LogP_diff"), ("TPSA", "TPSA_diff"))

FEATURES = [
    "Bandgap", "Mixture", "HeteroEndFrag", "HeteroSym", "BthAsymStr",
    "UnifChainLen", "MACl_additive",
    "HOMO_avg", "LUMO_avg", "HOMO_LUMO_gap", "HOMO_diff", "LUMO_diff",
    "Dipole_avg", "ESP_max_avg", "ESP_min_avg", "ESP_range", "MPI_avg",
    "Vol_avg", "Vol_ratio", "Rho_avg", "MW_avg", "LogP_avg", "LogP_diff",
    "TPSA_avg", "TPSA_diff", "HBA_total", "HBD_total", "FCsp3_avg", "AR_total",
    "RB_total", "sp_total", "sp2_total", "sp3_total", "HA_total", "SC_total",
]


def pair_features(m1: dict, m2: dict, r: float, bandgap: float,
                  macl: int, mixture: int = 1) -> dict:
    """35-D vector for a co-SAM of (m1, m2) at mole fraction r of m1."""
    f = {"Bandgap": bandgap, "Mixture": mixture, "MACl_additive": macl}
    for k in AVG:
        f[f"{k}_avg"] = r * m1[k] + (1 - r) * m2[k]
    for k, name in DIFF:
        f[name] = abs(m1[k] - m2[k])
    f["HOMO_LUMO_gap"] = f["LUMO_avg"] - f["HOMO_avg"]
    f["ESP_range"] = f["ESP_max_avg"] - f["ESP_min_avg"]
    f["Vol_ratio"] = m1["Vol"] / m2["Vol"]
    for k, name in SUM.items():
        f[f"{name}_total"] = m1[k] + m2[k]
    sym1, sym2 = int(m1["Symmetric"]), int(m2["Symmetric"])
    f["HeteroSym"] = 1 if sym1 != sym2 else 0
    f["BthAsymStr"] = 1 if (sym1 == 0 and sym2 == 0) else 0
    f["HeteroEndFrag"] = 1 if (int(m1["HeteroEndFrag"]) or int(m2["HeteroEndFrag"])) else 0
    f["UnifChainLen"] = 1 if m1["Chain_length"] == m2["Chain_length"] else 0
    return f


def load_molecules() -> list:
    """mol_prop.csv rows merged with the Symmetric/Chain_length/HeteroEndFrag flags."""
    prop = pd.read_csv(MOL_PROP_CSV)
    smi = pd.read_csv(SMILES_CSV).set_index("SMILES")
    mols = []
    for _, r in prop.iterrows():
        row = r.to_dict()
        row.update({k: smi.loc[r.SMILES, k] for k in
                    ("Symmetric", "Chain_length", "HeteroEndFrag")})
        mols.append(row)
    return mols


def validate_against_ml_inputs(mols) -> float:
    """Rebuild every row of ml_inputs.csv; return the largest absolute deviation."""
    X = pd.read_csv(ML_INPUTS_CSV)
    exp = pd.read_csv(EXP_DATA_CSV)
    idx = {m["SMILES"]: m for m in mols}
    rows = [pair_features(idx[r.SAM_1], idx[r.SAM_2], float(r.SAMs_ratio),
                          float(r.Bandgap), int(r.MACl_additive), int(r.Mixture))
            for _, r in exp.iterrows()]
    built = pd.DataFrame(rows)[FEATURES]
    return float((built - X[FEATURES]).abs().max().max())


def locate_4pabcz(mols) -> int:
    """Row index of 4PABCz, identified by its tabulated HOMO."""
    homo = np.array([m["HOMO"] for m in mols[:38]])
    return int(np.argmin(np.abs(homo - FOUR_PABCZ_HOMO)))


def predict_pair(model, m1: dict, m2: dict, r: float,
                 bandgap: float, macl: int) -> float:
    f = pair_features(m1, m2, r, bandgap, macl)
    return float(model.predict(np.array([[f[k] for k in FEATURES]]))[0])


# Plotting helpers
def _setup_plot_style():
    import logging

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    logging.getLogger("fontTools.subset").setLevel(logging.ERROR)
    plt.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"],
        "font.size": 7,
        "axes.labelsize": 7.4,
        "axes.titlesize": 7.6,
        "axes.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelpad": 2.0,
        "xtick.labelsize": 6.4,
        "ytick.labelsize": 6.4,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.fontsize": 6.2,
        "legend.frameon": False,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    return plt


def fs(points: float) -> float:
    """Scale an explicit font size by the global factor."""
    return points * FONT_SCALE


def panel_letter(ax, letter: str, dx: float = -0.16, dy: float = 1.04,
                 weight: str = "bold"):
    ax.text(dx, dy, str(letter).upper(), transform=ax.transAxes, fontsize=fs(9.4),
            fontweight=weight, va="bottom", ha="left")


def save_figure(fig, name: str) -> Path:
    """Write a 600 dpi PNG."""
    path = _sub(_SUB) / name
    fig.savefig(path, dpi=600, bbox_inches="tight", pad_inches=0.02)
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"  figure -> {path.name}")
    return path


# PART 1: Dataset structure
def variance_components(X: pd.DataFrame, key):
    """One-way random-effects decomposition (unbalanced groups)."""
    groups = [v.to_numpy() for _, v in X.groupby(key)["PCE"] if len(v) > 1]
    N = sum(len(g) for g in groups)
    k = len(groups)
    grand = np.concatenate(groups).mean()
    ssb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ssw = sum(((g - g.mean()) ** 2).sum() for g in groups)
    msb, msw = ssb / (k - 1), ssw / (N - k)
    n0 = (N - sum(len(g) ** 2 for g in groups) / N) / (k - 1)
    var_b = max((msb - msw) / n0, 0.0)
    return float(var_b), float(msw)


def run_dataset_structure() -> pd.DataFrame:
    global _SUB
    _SUB = DIR_GENERALIZATION
    """Records, compositions, within-composition SD, ICC, noise floor, replicates.

    Returns the ''metric''/''value'' table written as ''dataset_structure.csv''.
    """
    t0 = time.time()
    _section("dataset structure")
    X, exp, feats = load_tables()
    key = composition_key(X, feats)
    pair = pair_key(exp)

    sizes = X.groupby(key).size()
    grp = X.groupby(key)["PCE"]
    per_cell = pd.DataFrame({
        "n_devices": sizes,
        "PCE_mean": grp.mean(),
        "PCE_sd": grp.std(ddof=1),
        "PCE_range": grp.max() - grp.min(),
    }).reset_index(drop=True)

    var_b, var_w = variance_components(X, key)
    icc = var_b / (var_b + var_w)

    mad = X.groupby(key)["PCE"].apply(lambda s: float(np.mean(np.abs(s - s.median()))))
    floor_rep = float(np.average(mad[sizes >= 2], weights=sizes[sizes >= 2]))

    tr, te = train_test_split(np.arange(len(X)), train_size=0.75,
                              shuffle=True, random_state=RANDOM_STATE)
    leaked = float(np.mean([p in set(pair[tr]) for p in pair[te]]))

    rep_comp = float((sizes >= 2).mean())
    rep_dev = float(sizes[sizes >= 2].sum() / sizes.sum())

    rows = [
        ("device records", len(X)),
        ("distinct compositions (identical 35-D vector)", len(sizes)),
        ("molecules", len(set(exp.SAM_1.astype(str)) | set(exp.SAM_2.astype(str)))),
        ("unordered molecule pairs", len(set(pair))),
        ("devices per composition (mean)", round(float(sizes.mean()), 2)),
        ("devices per composition (median)", int(sizes.median())),
        ("devices per composition (max)", int(sizes.max())),
        ("compositions measured once", int((sizes == 1).sum())),
        ("share of compositions that are replicated", round(rep_comp, 4)),
        ("share of devices in a replicated composition", round(rep_dev, 4)),
        ("within-composition SD, median (pp)", round(float(per_cell.PCE_sd.median()), 3)),
        ("within-composition SD, mean (pp)", round(float(per_cell.PCE_sd.mean()), 3)),
        ("within-composition range, median (pp)",
         round(float(per_cell.loc[per_cell.n_devices >= 2, "PCE_range"].median()), 3)),
        ("compositions whose replicates share an identical PCE",
         int((per_cell.loc[per_cell.n_devices >= 2, "PCE_range"] < 1e-9).sum())),
        ("replicate noise floor |PCE - median| (replicated, pp)", round(floor_rep, 3)),
        ("variance between compositions", round(var_b, 3)),
        ("variance within compositions", round(var_w, 3)),
        ("ICC (between / total)", round(icc, 3)),
        ("random-split test devices whose pair is also in training", round(leaked, 4)),
    ]
    df = pd.DataFrame(rows, columns=["metric", "value"])
    _preview(df, "dataset structure")
    _done("dataset", t0)
    return df


# PART 2: Generalization at four levels
def lomo_splits(m1, m2):
    """Leave-one-molecule-out: hold every pair containing that molecule."""
    out = []
    for g in sorted(set(m1) | set(m2)):
        te = np.where((m1 == g) | (m2 == g))[0]
        tr = np.where((m1 != g) & (m2 != g))[0]
        if len(tr) and len(te):
            out.append((tr, te))
    return out


def run_generalization() -> dict:
    global _SUB
    _SUB = DIR_GENERALIZATION
    """random / composition-grouped / pair-grouped / leave-one-molecule-out."""
    t0 = time.time()
    _section("generalization: four CV levels")
    X_df, exp, feats = load_tables()
    X = X_df[feats].to_numpy()
    y = X_df["PCE"].to_numpy()
    comp = composition_key(X_df, feats)
    pair = pair_key(exp)
    m1 = exp["SAM_1"].astype(str).to_numpy()
    m2 = exp["SAM_2"].astype(str).to_numpy()

    scheme_defs = {
        "random-5fold": (list(KFold(5, shuffle=True, random_state=42).split(X)), CV_SEEDS),
        "composition-grouped-5fold": (list(GroupKFold(5).split(X, y, comp)), CV_SEEDS),
        "pair-grouped-5fold": (list(GroupKFold(5).split(X, y, pair)), CV_SEEDS),
        "leave-one-molecule-out": (lomo_splits(m1, m2), CV_SEEDS[:1]),
    }

    rows, oof = [], []
    for name, (splits, seeds) in scheme_defs.items():
        for seed in seeds:
            pred = oof_predictions(X, y, splits, seed=seed)
            ok = ~np.isnan(pred)
            if seed == RANDOM_STATE:
                oof.append(pd.DataFrame({"scheme": name,
                                         "row": np.where(ok)[0],
                                         "y_true": y[ok],
                                         "y_pred": pred[ok]}))
            m = metrics(y[ok], pred[ok])
            m.update(cluster_bootstrap(y[ok], pred[ok], comp[ok]))
            rows.append(dict(scheme=name, seed=seed, **m))
            print(f"  {name:<28} seed={seed:<5} R2={m['R2']:.3f}  MAE={m['MAE']:.3f}  "
                  f"within1={m['within_1pp']:.2f}")

    df = pd.DataFrame(rows)
    agg = (df.groupby("scheme")
             .agg(R2=("R2", "mean"), R2_sd=("R2", "std"), MAE=("MAE", "mean"),
                  MAE_sd=("MAE", "std"), within_1pp=("within_1pp", "mean"),
                  within_1_5pp=("within_1_5pp", "mean"),
                  within_2pp=("within_2pp", "mean"),
                  R2_lo=("R2_lo", "mean"), R2_hi=("R2_hi", "mean"), n=("R2", "size"))
             .reset_index())
    agg["order"] = agg.scheme.map({s: i for i, s in enumerate(scheme_defs)})
    agg = agg.sort_values("order").drop(columns="order")

    oof_df = pd.concat(oof, ignore_index=True)
    print(f"  out-of-fold predictions kept in memory ({len(oof_df)} rows)")
    _preview(agg, "generalization table")
    _done("generalization", t0)
    return dict(agg=agg, oof=oof_df)


# PART 3: Out-of-fold SHAP windows
def _bin_label(lo, hi) -> str:
    return f">{lo:g}" if hi > 50 else f"{lo:g}\u2013{hi:g}"


def run_shap_windows() -> pd.DataFrame:
    global _SUB
    _SUB = DIR_MECHANISM
    """Out-of-fold SHAP for HBA_total, HOMO_avg and Vol_ratio.\n\n    Attribution regimes: composition-grouped, pair-grouped and LOMO.\n    """
    t0 = time.time()
    _section("mechanism: out-of-fold SHAP windows")
    X_df, exp, feats = load_tables()
    X = X_df[feats].to_numpy()
    y = X_df["PCE"].to_numpy()
    pair = pair_key(exp)

    # composition-grouped out-of-fold
    comp = composition_key(X_df, feats)
    oof_comp = np.full((len(X), len(feats)), np.nan, dtype=np.float32)
    for tr, te in GroupKFold(5).split(X, y, comp):
        m = catboost()
        m.fit(X[tr], y[tr])
        oof_comp[te] = shap.TreeExplainer(m).shap_values(X[te])
    assert not np.isnan(oof_comp).any(), "some rows were not attributed"

    # pair-grouped out-of-fold
    oof_pair = np.full((len(X), len(feats)), np.nan, dtype=np.float32)
    stab = []
    for k, (tr, te) in enumerate(GroupKFold(5).split(X, y, pair), 1):
        m = catboost()
        m.fit(X[tr], y[tr])
        sv = shap.TreeExplainer(m).shap_values(X[te])
        oof_pair[te] = sv
        for feat, spec in SHAP_SPEC.items():
            j = feats.index(feat)
            v, s = X[te, j], sv[:, j]
            for gname, (i0, i1, sign) in spec["groups"].items():
                lo, hi = spec["edges"][i0], spec["edges"][i1]
                mask = (v >= lo) & (v < hi)
                if mask.sum() < 10:
                    continue
                ok = (s[mask] > 0).mean() if sign > 0 else (s[mask] < 0).mean()
                stab.append(dict(feature=feat, group=gname, fold=k,
                                 n=int(mask.sum()),
                                 mean_shap=round(float(s[mask].mean()), 3),
                                 frac_expected=round(float(ok), 3)))
        print(f"  fold {k}/5 attributed ({len(te)} rows)")
    assert not np.isnan(oof_pair).any(), "some rows were not attributed"

    # leave-one-molecule-out
    oof_sum = np.zeros((len(X), len(feats)))
    oof_cnt = np.zeros(len(X))
    s1, s2 = exp.SAM_1.astype(str).to_numpy(), exp.SAM_2.astype(str).to_numpy()
    for g in sorted(set(s1) | set(s2)):
        te = (s1 == g) | (s2 == g)
        m = catboost()
        m.fit(X[~te], y[~te])
        oof_sum[te] += shap.TreeExplainer(m).shap_values(X[te])
        oof_cnt[te] += 1
    assert (oof_cnt > 0).all(), "some rows were not attributed"
    oof_lomo = (oof_sum / oof_cnt[:, None]).astype(np.float32)

    bins_rows = []
    for regime, oof in (("composition", oof_comp), ("pair", oof_pair),
                        ("lomo", oof_lomo)):
        for feat, spec in SHAP_SPEC.items():
            j = feats.index(feat)
            v, s = X[:, j], oof[:, j]
            for k, (lo, hi) in enumerate(zip(spec["edges"][:-1], spec["edges"][1:])):
                mask = (v >= lo) & (v < hi)
                bins_rows.append(dict(regime=regime, feature=feat, bin=k, lo=lo, hi=hi,
                                      label=_bin_label(lo, hi), n=int(mask.sum()),
                                      mean_shap=round(float(s[mask].mean()), 3),
                                      frac_positive=round(float((s[mask] > 0).mean()), 3)))
    bins = pd.DataFrame(bins_rows)

    stab = pd.DataFrame(stab)
    print("\n  stability (mean over folds):")
    _preview(stab.groupby(["feature", "group"])[["frac_expected"]].mean().round(3), "stability table")

    mols = load_molecules()[:38]

    def _cls(sm):
        if "C(O)=O" in sm or "C(=O)(O)" in sm:
            return "acid"
        if "[Si]" in sm:
            return "silane"
        return "other"

    kinds = {m["SMILES"]: _cls(m["SMILES"]) for m in mols}
    bad = np.array([
        any(k in ("acid", "silane") for k in (kinds.get(a, "other"), kinds.get(b, "other")))
        for a, b in zip(exp.SAM_1.astype(str), exp.SAM_2.astype(str))])
    j = feats.index("HOMO_avg")
    h, s_h = X[:, j], oof_pair[:, j]
    deep = h < -5.6
    conf = pd.DataFrame([
        dict(subset="deep, contains acid/silane", n=int((deep & bad).sum()),
             mean_shap=round(float(s_h[deep & bad].mean()), 3),
             frac_negative=round(float((s_h[deep & bad] < 0).mean()), 3)),
        dict(subset="deep, no acid/silane", n=int((deep & ~bad).sum()),
             mean_shap=round(float(s_h[deep & ~bad].mean()), 3),
             frac_negative=round(float((s_h[deep & ~bad] < 0).mean()), 3)),
    ])
    _preview(conf, "rule bin confidence")
    _done("windows", t0)
    return bins


# PART 4: Homotypic control
def bootstrap_ci(a, b, n_boot: int = N_BOOT_HOMOTYPIC, seed: int = BOOT_SEED_HOMOTYPIC):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        aa = a[rng.integers(0, len(a), len(a))]
        bb = b[rng.integers(0, len(b), len(b))]
        d.append(aa.mean() - bb.mean())
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(lo), float(hi)


def run_homotypic() -> pd.DataFrame:
    global _SUB
    _SUB = DIR_MECHANISM
    """Complementary vs homotypic mixtures on composition means, by bandgap range."""
    t0 = time.time()
    _section("mechanism: complementary vs homotypic control")
    X, exp, feats = load_tables()
    mi = (X["Mixture"] == 1).to_numpy()
    key = composition_key(X, feats)[mi]
    sub = X.loc[mi].copy()
    sub["key"] = key
    sub["PCE_c"] = sub.PCE - sub.groupby(sub.Bandgap.round(2)).PCE.transform("mean")
    comp = (sub.groupby("key")
               .agg(PCE_c=("PCE_c", "mean"), bandgap=("Bandgap", "first"),
                    sym=("HeteroSym", "first"))
               .reset_index())

    rows = []
    for name, lo, hi in HOMOTYPIC_RANGES:
        g = comp[(comp.bandgap >= lo) & (comp.bandgap < hi)]
        a = g.PCE_c[g.sym == 1].to_numpy()
        c = g.PCE_c[g.sym == 0].to_numpy()
        clo, chi = bootstrap_ci(a, c)
        rows.append(dict(range=name, n_homotypic=len(c), n_complementary=len(a),
                         delta_pp=round(float(a.mean() - c.mean()), 3),
                         ci95_lo=round(clo, 3), ci95_hi=round(chi, 3),
                         ci95_pp=round(float((chi - clo) / 2), 3)))

    a = comp.PCE_c[comp.sym == 1].to_numpy()
    c = comp.PCE_c[comp.sym == 0].to_numpy()
    clo, chi = bootstrap_ci(a, c)
    rows.append(dict(range="pooled", n_homotypic=len(c), n_complementary=len(a),
                     delta_pp=round(float(a.mean() - c.mean()), 3),
                     ci95_lo=round(clo, 3), ci95_hi=round(chi, 3),
                     ci95_pp=round(float((chi - clo) / 2), 3)))
    df = pd.DataFrame(rows)
    _preview(df, "homotypic control")
    _done("homotypic", t0)
    return df


# PART 5: Design-rule support and candidate library
def n_pairs(rows: pd.DataFrame) -> int:
    return len({tuple(sorted((str(a), str(b))))
                for a, b in zip(rows["SAM_1"], rows["SAM_2"])})


def run_descriptor_rules() -> pd.DataFrame:
    global _SUB
    _SUB = DIR_RANKING
    t0 = time.time()
    _section("ranking: rule support and candidate library")
    X, exp, feats = load_tables()
    mi = (X["Mixture"] == 1).to_numpy()
    sub, exp_mix = X.loc[mi], exp.loc[mi]

    rows = []
    keep_core = np.ones(len(sub), dtype=bool)
    for name, rule in WINDOWS_CORE.items():
        m = np.asarray(rule(sub), dtype=bool)
        keep_core &= m
        rows.append(dict(rule=name, kind="Fig. 2 window", records_alone=int(m.sum()),
                         pairs_alone=n_pairs(exp_mix.loc[m]),
                         records_cumulative=int(keep_core.sum()),
                         pairs_cumulative=n_pairs(exp_mix.loc[keep_core])))
    rows.append(dict(rule="core four (joint)", kind="cumulative",
                     records_alone=int(keep_core.sum()),
                     pairs_alone=n_pairs(exp_mix.loc[keep_core]),
                     records_cumulative=int(keep_core.sum()),
                     pairs_cumulative=n_pairs(exp_mix.loc[keep_core])))

    keep = keep_core.copy()
    for name, rule in WINDOWS_EXTRA.items():
        keep &= np.asarray(rule(sub), dtype=bool)
        rows.append(dict(rule="+ " + name, kind="cumulative",
                         records_alone=int(np.asarray(rule(sub), bool).sum()),
                         pairs_alone=n_pairs(exp_mix.loc[np.asarray(rule(sub), bool)]),
                         records_cumulative=int(keep.sum()),
                         pairs_cumulative=n_pairs(exp_mix.loc[keep])))
    df = pd.DataFrame(rows)
    _preview(df, "rule support")

# candidate library
    from rdkit import Chem
    smi = pd.read_csv(SMILES_CSV)
    used = set(exp.SAM_1.astype(str)) | set(exp.SAM_2.astype(str))
    thio = Chem.MolFromSmarts("[cX3]-[S]-[CH3]")
    lib_rows, hits = [], []
    for _, r in smi.iterrows():
        mol = Chem.MolFromSmiles(str(r.SMILES))
        if mol is None:
            continue
        match = bool(mol.HasSubstructMatch(thio))
        lib_rows.append(dict(smiles=str(r.SMILES),
                             has_device_records=bool(str(r.SMILES) in used),
                             symmetric=int(r.Symmetric), aryl_S_Me=match))
        if match and int(r.Symmetric) == 1:
            hits.append(str(r.SMILES))
    lib = pd.DataFrame(lib_rows)
    print(f"\n  library: {len(lib)} molecules, {int(lib.has_device_records.sum())} with "
          f"device records, {len(hits)} symmetric aryl-S-Me match(es)")

    last = lib.iloc[-1]
    row39 = dict(smiles=last.smiles, symmetric=int(last.symmetric),
                 aryl_S_Me=bool(last.aryl_S_Me),
                 has_device_records=bool(last.has_device_records),
                 matches_row39=bool(str(last.smiles) in hits))
    row39["pass"] = bool(row39["symmetric"] == 1 and row39["aryl_S_Me"]
                         and not row39["has_device_records"])
    print(f"  row 39 SMILES check: symmetric carbazole + aryl-S-Me = "
          f"{'PASS' if row39['pass'] else 'FAIL'}; "
          f"device records = {row39['has_device_records']}")
    _done("rules", t0)
    return df


# PART 6: Candidate-pair ranking
def run_partner_ranking() -> dict:
    global _SUB
    _SUB = DIR_RANKING
    """The 38 candidate partners of the new molecule at 3:2 / 1.67 eV / MACl = 1."""
    t0 = time.time()
    _section("ranking: candidate-partner ranking")
    mols = load_molecules()
    max_diff = validate_against_ml_inputs(mols)
    print(f"  feature rebuild vs ml_inputs.csv: max |diff| = {max_diff:.2e}")

    model = load_model()
    i4 = locate_4pabcz(mols)
    ratio, eg, macl = TARGET["ratio"], TARGET["bandgap"], TARGET["macl"]

    partner = pd.DataFrame([
        dict(j=j, B=mols[j]["SMILES"],
             pred=float(predict_pair(model, mols[j], mols[38], ratio, eg, macl)))
        for j in range(len(mols)) if j != 38])
    partner = partner.sort_values("pred", ascending=False).reset_index(drop=True)
    partner["rank"] = partner.index + 1

    top = partner.iloc[0]
    print(f"  best partner: row {int(top.j)} at {top.pred:.2f}%  "
          f"(manuscript {CHAMPION['pred']:.2f})")
    print(f"  runner-up   : {partner.iloc[1].pred:.2f}%")
    meta = dict(validation_max_abs_diff=max_diff, n_partners=len(partner),
                target_pred=round(float(top.pred), 2), four_pabcz_row=i4)
    _done("ranking", t0)
    return dict(meta=meta, partner=partner)


# PART 7: MSEC repeatability harness (optional)
_MSEC_PATTERNS = None


def _motif_hit(ids: set, smarts) -> bool:
    """True when any candidate KRFP matches one of the motif SMARTS."""
    if not ids:
        return False
    from rdkit import Chem

    if isinstance(smarts, str):
        smarts = (smarts,)
    queries = [Chem.MolFromSmarts(item) for item in smarts]
    _ensure_msec_patterns()
    for raw in ids:
        try:
            bit = int(str(raw).split("_")[-1])
            pattern = _MSEC_PATTERNS[bit]
            pattern.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(pattern)
            if any(pattern.HasSubstructMatch(q) for q in queries if q):
                return True
        except Exception:
            continue
    return False


def _ensure_msec_patterns():
    global _MSEC_PATTERNS
    if _MSEC_PATTERNS is None:
        from skfp.fingerprints import KlekotaRothFingerprint
        _MSEC_PATTERNS = KlekotaRothFingerprint(n_jobs=1).patterns


def _krfp_ids(text: str) -> set:
    return {f"krfp_{int(m)}" for m in re.findall(r"krfp[_\s\-]*(\d{1,4})", text)}


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 1.0


def _iqr(values):
    if not values:
        return None
    if len(values) == 1:
        return 0.0
    q = statistics.quantiles(values, n=4)
    return float(q[2] - q[0])


def _msec_weight_row() -> pd.DataFrame:
    return pd.read_csv(ACIN_WEIGHTS_CSV).set_index("krfp_idx").T


def _build_msec_agent(agent_cls, api_key: str, base_url: str, model: str):
    agent = agent_cls(api_key=api_key, base_url=base_url,
                      model=model, temperature=MSEC_TEMPERATURE,
                      descriptor_top_n=MSEC_DESCRIPTOR_TOP_N)
    agent.structure_batch = 30
    agent.batch_items = 60
    agent.concurrency = 0
    agent.max_concurrency = 3
    return agent


def _build_msec_deps(base_dir: Path) -> Path:
    import ml_eval
    from sklearn.model_selection import train_test_split

    dataset = pd.read_csv(ML_INPUTS_CSV)
    x = dataset.iloc[:, :-1]
    y = dataset.iloc[:, -1]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, train_size=MSEC_TRAIN_SIZE, shuffle=True,
        random_state=RANDOM_STATE)
    me = ml_eval.ME(
        str(ML_MODELS_DIR), x, y, x_train, y_train, x_test, y_test,
        random_state=42, base_dir=str(base_dir))
    out = me.deps(model_sel=CATBOOST_MODEL,
                  fitting_model=MSEC_FITTING_MODEL, dpi=MSEC_DEPS_DPI)
    return Path(out)


def _msec_run_once(agent, dep_dir):
    package = agent.data_prep(
        shap_dependency_img_path=str(dep_dir),
        substructure_img_path=str(MSEC_SUB_DIR),
        df_shap_descriptor_vec=pd.read_csv(_msec_shap_csv()),
        acin_substructure_weight=_msec_weight_row(),
    )
    vlm = agent.vlm_perception(package)
    obs = vlm["substructure_observations"]
    evidence = agent.hierarchy_checker(obs, package["acin_substructure_weights"])
    stats = getattr(agent, "verification", {})
    report = agent.cot_reasoner(evidence, package["shap_descriptor_text"],
                                vlm["shap_dependence_observations"])
    checks = report.get("checks", {}) if isinstance(report, dict) else {}
    pool_ids = set(checks.get("pool_ids") or [])
    text = report.get("human_readable_summary", "") if isinstance(report, dict) else str(report)
    recs = report.get("recommended_substructures") or [] if isinstance(report, dict) else []
    rec_ids = set()
    for item in recs:
        raw = item.get("substructure_idx") if isinstance(item, dict) else item
        match = re.search(r"krfp[_\s\-]*(\d{1,4})", str(raw))
        if match:
            rec_ids.add(f"krfp_{int(match.group(1))}")
    return ({e["substructure_idx"] for e in evidence}, text, stats,
            rec_ids, pool_ids)


def _ensure_msec_substructures(n: int = 100) -> None:
    try:
        have = len([p for p in Path(MSEC_SUB_DIR).glob("krfp_*.png")]) if Path(MSEC_SUB_DIR).is_dir() else 0
        if have >= n:
            return
        from acin_spectrum import render_top_k_substructures
        weights = pd.read_csv(ACIN_WEIGHTS_CSV)
        written = render_top_k_substructures(weights, MSEC_SUB_DIR, top_k=n)
        order = np.argsort(-weights["weights"].to_numpy())[: len(written)]
        for path, idx in zip(written, order):
            Path(path).rename(Path(path).with_name(f"krfp_{int(idx)}.png"))
        print(f"  substructures: rendered top {n} to {MSEC_SUB_DIR}")
    except Exception as exc:                                    # noqa: BLE001
        print(f"  substructures: could not render top {n} ({type(exc).__name__}: {exc})")


def run_msec_repeat() -> None:
    """N constrained MSEC runs (paid API, opt-in)."""
    global _SUB
    _SUB = DIR_MSEC
    t0 = time.time()
    _section("MSEC repeatability (paid API)")
    api_key = os.getenv("AGENT_API_KEY", "")
    base_url = os.getenv("AGENT_BASE_URL", "")
    model = os.getenv("AGENT_MODEL_NAME", "")
    if not (api_key and base_url and model):
        print("  skipped: AGENT_API_KEY / AGENT_BASE_URL / AGENT_MODEL_NAME not set")
        return
    try:
        sys.path.insert(0, str(PROJECT_ROOT))
        from msec import MSECAgent
    except Exception as exc:                                    # noqa: BLE001
        print(f"  skipped: cannot import msec ({type(exc).__name__}: {exc})")
        return

    _ensure_msec_substructures(MSEC_SUBSTRUCTURES)
    valid = set(pd.read_csv(ACIN_WEIGHTS_CSV).iloc[:, 0].astype(str))
    rows, sets, rids = [], [], []
    csv_path = EXP_DIR / DIR_MSEC / "msec_repeat.csv"
    start_run = 0
    if csv_path.exists():
        old = pd.read_csv(csv_path, encoding="utf-8-sig")
        rows = old.to_dict("records")
        start_run = max((int(item.get("run", 0)) for item in rows), default=0)
        print(f"  resuming: {len(rows)} run(s) already in msec_repeat.csv")
    tmp_dir = PROJECT_ROOT / "temp" / "msec_deps"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        dep_dir = _build_msec_deps(tmp_dir)
        print(f"  dependency plots (50 dpi, temporary): {dep_dir}")
    except Exception as exc:                                    # noqa: BLE001
        print(f"  dependency plots unavailable ({type(exc).__name__}: {exc})")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return
    try:
        for run_no in range(start_run + 1, MSEC_RUNS_CONSTRAINED + 1):
            tag = f"constrained_run{run_no}"
            t1 = time.time()
            error, ids, text, stats = "", set(), "", {}
            rec_ids, pool_ids = set(), set()
            for attempt in (1, 2):
                try:
                    agent = _build_msec_agent(MSECAgent, api_key, base_url, model)
                    ids, text, stats, rec_ids, pool_ids = _msec_run_once(agent, dep_dir)
                    break
                except Exception as exc:                            # noqa: BLE001
                    error = f"{type(exc).__name__}: {exc}"
                    time.sleep(2)
            sets.append(ids)
            in_text = _krfp_ids(text)
            rids.append(in_text)
            invalid = {k for k in in_text if k not in valid}
            rec_bare = {str(i).split("_")[-1] for i in rec_ids}
            if not rec_ids:
                print(f"  {tag}: warning - no recommended_substructures")
            pool_bare = {str(i).split("_")[-1] for i in pool_ids}
            flags = dict(carbazole=_motif_hit(rec_bare, CARBAZOLE_SMARTS),
                         aryl_s=_motif_hit(rec_bare, ARYL_S_SMARTS),
                         arene=_motif_hit(rec_bare, ARENE_SMARTS),
                         tetra=_motif_hit(rec_bare, TETRA_SMARTS))
            pool_flags = dict(
                carbazole=_motif_hit(pool_bare, CARBAZOLE_SMARTS),
                aryl_s=_motif_hit(pool_bare, ARYL_S_SMARTS),
                arene=_motif_hit(pool_bare, ARENE_SMARTS),
                tetra=_motif_hit(pool_bare, TETRA_SMARTS))
            rows.append(dict(run=run_no, tag=tag, kept=stats.get("kept"),
                             seen=stats.get("seen"),
                             verified_rate=stats.get("verified_rate"),
                             report_mentions=len(in_text), recommended=len(rec_ids), pool=len(pool_ids),
                             invalid_ids=len(invalid),
                             invalid_share=(len(invalid) / len(in_text)
                                            if in_text else 0.0),
                             carbazole=flags["carbazole"],
                             aryl_s=flags["aryl_s"],
                             arene=flags["arene"],
                             tetra=flags["tetra"],
                             pool_carbazole=pool_flags["carbazole"],
                             pool_aryl_s=pool_flags["aryl_s"],
                             pool_arene=pool_flags["arene"],
                             pool_tetra=pool_flags["tetra"],
                             error=error, seconds=round(time.time() - t1, 1)))
            _write_csv(pd.DataFrame(rows), "msec_repeat.csv")
            print(f"  {tag}: kept={len(ids)} seen={stats.get('seen')} "
                  f"error={error or '-'}")

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    df = pd.DataFrame(rows)
    pair_j = [_jaccard(a, b) for a, b in itertools.combinations(sets, 2)]
    rep_j = [_jaccard(a, b) for a, b in itertools.combinations(rids, 2)]
    seen, kept = int(df["seen"].sum()), int(df["kept"].sum())
    summary = dict(
        runs=len(rows),
        failed=int((df["error"] != "").sum()),
        seen=seen, kept=kept,
        reject_rate=round(1 - kept / seen, 3) if seen else None,
        mean_set_size=(float(sum(map(len, sets)) / len(sets))
                       if sets else None),
        mean_jaccard=float(sum(pair_j) / len(pair_j)) if pair_j else None,
        median_jaccard=float(statistics.median(pair_j)) if pair_j else None,
        iqr_jaccard=_iqr(pair_j),
        min_jaccard=float(min(pair_j)) if pair_j else None,
        mean_report_jaccard=float(sum(rep_j) / len(rep_j)) if rep_j else None,
        median_report_jaccard=float(statistics.median(rep_j)) if rep_j else None,
        mean_invalid_share=float(df["invalid_share"].mean()),
        carbazole_rate=float(df["carbazole"].mean()),
        aryl_s_rate=float(df["aryl_s"].mean()),
        arene_rate=float(df["arene"].mean()),
        tetra_rate=float(df["tetra"].mean()),
        pool_carbazole_rate=float(df["pool_carbazole"].mean()),
        pool_aryl_s_rate=float(df["pool_aryl_s"].mean()),
        pool_arene_rate=float(df["pool_arene"].mean()),
        pool_tetra_rate=float(df["pool_tetra"].mean()),
    )
    _summary_block("summary", summary)
    _done("msec", t0)


# PART 8: Figures
def _panel_profile(ax, oof: pd.DataFrame, gen: pd.DataFrame):
    """Tolerance curves for the four CV schemes, with an inset table."""
    gen = gen.set_index("scheme")
    marks = TOLERANCE_MARKS

    table = []
    for name, lab, col in zip(CV_ORDER, CV_LABELS, CV_COLOURS):
        d = oof[oof.scheme == name]
        err = np.sort(np.abs(d.y_pred.to_numpy() - d.y_true.to_numpy()))
        knots = np.unique(np.round(np.concatenate(
            [np.arange(0.5, 3.001, 0.1), marks]), 3))
        kv = np.searchsorted(err, knots, side="right") / err.size * 100
        smooth = PchipInterpolator(knots, kv)
        tt = np.linspace(0.5, 3.0, 1200)
        ax.plot(tt, smooth(tt), color=col, lw=0.9, solid_capstyle="round",
                solid_joinstyle="round", zorder=3)
        vals = []
        for mk in marks:
            v = float((err <= mk).mean()) * 100
            vals.append(v)
            ax.plot(mk, v, "o", ms=2.2, color=col, zorder=4)
        table.append((lab, float(gen.loc[name, "R2"]), vals, col))

    for tt in marks:
        ax.axvline(tt, color="0.86", lw=0.5, ls=(0, (2, 2)), zorder=0)

    from matplotlib.patches import Rectangle
    xs = dict(name=0.215, v0=0.672, v1=0.772, v2=0.872, r2=0.962)
    ys = [0.250, 0.190, 0.130, 0.070]
    ax.add_patch(Rectangle((0.175, 0.020), 0.820, 0.355, transform=ax.transAxes,
                           facecolor="white", edgecolor="none", zorder=1))
    for xi, lab in zip((xs["v0"], xs["v1"], xs["v2"]), ("1.0", "1.5", "2.0")):
        ax.text(xi, 0.345, lab, transform=ax.transAxes, fontsize=fs(4.6),
                color="0.35", ha="center")
    ax.text(xs["r2"], 0.345, r"$R^2$", transform=ax.transAxes,
            fontsize=fs(4.8), color="0.35", ha="center")
    for y, (lab, r2, vals, col) in zip(ys, table):
        ax.plot([xs["name"] - 0.035], [y], marker="s", ms=2.4, color=col,
                transform=ax.transAxes, clip_on=False)
        ax.text(xs["name"], y, lab, transform=ax.transAxes,
                fontsize=fs(4.6), va="center")
        for xi, v in zip((xs["v0"], xs["v1"], xs["v2"]), vals):
            ax.text(xi, y, f"{v:.0f}", transform=ax.transAxes,
                    fontsize=fs(4.8), va="center", ha="center")
        ax.text(xs["r2"], y, f"{r2:.2f}", transform=ax.transAxes,
                fontsize=fs(4.8), va="center", ha="center")

    ax.set_xlim(0.5, 3.0)
    ax.set_ylim(40, 100)
    ax.set_xticks([0.5, 1, 1.5, 2, 2.5, 3])
    ax.set_yticks([40, 60, 80, 100])
    ax.set_xlabel("Tolerance |\u0394PCE| (pp)")
    ax.set_ylabel("Devices within tolerance (%)")


def _panel_bins(ax, feature: str, window_idx, letter: str, xlabel: str,
                labels=None, show_legend: bool = False):
    """Binned mean SHAP under three attribution regimes."""
    df = pd.read_csv(_sub(DIR_MECHANISM) / "rule_bins.csv", encoding="utf-8-sig")
    df = df[df.feature == feature]
    regimes = [("composition", "Composition-grouped OOF", "#AFC2D4", -0.22),
               ("pair", "Pair-grouped OOF", NAVY, 0.0),
               ("lomo", "Molecule-held-out", TEAL, 0.22)]
    bins = sorted(df.lo.unique())
    for i in window_idx:
        ax.axvspan(i, i + 1, color="#E8EEF5", zorder=0, lw=0)
    for regime, label, col, dx in regimes:
        d = df[df.regime == regime].sort_values("lo").reset_index(drop=True)
        x = np.arange(len(d)) + 0.5 + dx
        for xi, v in zip(x, d.mean_shap):
            ax.vlines(xi, 0, v, color=col, lw=0.7, zorder=2)
            ax.plot(xi, v, "o", ms=2.2, color=col, zorder=3)
    ax.axhline(0, color="0.45", lw=0.5, zorder=1)
    if show_legend:
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        handles = [Line2D([], [], marker="o", ls="-", lw=0.7, ms=2.2,
                          color=c, label=lab) for _, lab, c, _ in regimes]
        handles.append(Patch(facecolor="#E8EEF5", edgecolor="none",
                             label="Agent-defined window"))
        ax.legend(handles=handles, loc="upper left", frameon=False,
                  fontsize=fs(4.0), handlelength=1.0, handletextpad=0.35,
                  borderaxespad=0.4)
    if labels is None:
        labels = [f"{lo:g}\u2013{hi:g}".replace("-", "\u2212")
                  for lo, hi in zip(sorted(df.lo.unique()), sorted(df.hi.unique()))]
    ax.set_xticks(np.arange(len(bins)) + 0.5)
    ax.set_xticklabels(labels, fontsize=fs(4.4))
    ax.set_xlim(-0.15, len(bins) + 0.15)
    lim = float(np.abs(df.mean_shap).max()) * 1.30 + 0.02
    ax.set_ylim(-lim, lim)
    ax.set_xlabel(xlabel, labelpad=2)
    ax.set_ylabel("Mean SHAP (%)")
    panel_letter(ax, letter)


def _panel_homotypic(ax, letter="d"):
    """Difference in PCE between complementary and homotypic mixtures."""
    df = pd.read_csv(_sub(DIR_MECHANISM) / "homotypic_control.csv", encoding="utf-8-sig")
    sub = df[df.range != "pooled"].reset_index(drop=True)
    pooled = df[df.range == "pooled"].iloc[0]
    ci95_pp = float(pooled.ci95_pp)
    y = np.arange(len(sub))[::-1]
    x_text = 1.52

    for yy, (_, r) in zip(y, sub.iterrows()):
        ax.hlines(yy, r.ci95_lo, r.ci95_hi, color=BLUE, lw=0.8, zorder=2)
        ax.plot(r.delta_pp, yy, "s", ms=3.4, color=BLUE, mec="white",
                mew=0.4, zorder=3)
        ax.text(x_text, yy, f"{r.delta_pp:+.2f} [{r.ci95_lo:.2f}, {r.ci95_hi:.2f}]",
                va="center", ha="right", fontsize=fs(4.6), color=BLUE)

    ax.text(x_text, len(sub) - 0.45, "\u0394 [95% CI]", ha="right", va="bottom",
            fontsize=fs(4.6), color="0.35")
    ax.axvline(0, color="0.45", lw=0.5, zorder=0)
    ax.hlines(-0.62, -0.2, x_text, color="0.88", lw=0.4, zorder=0)
    ax.plot(pooled.delta_pp, -1.18, "D", ms=3.6, color=RED, clip_on=False)
    ax.errorbar(pooled.delta_pp, -1.18, xerr=ci95_pp, fmt="none",
                ecolor=RED, elinewidth=0.7, capsize=1.4, clip_on=False)
    ax.text(x_text, -1.18,
            f"{pooled.delta_pp:+.2f} [{pooled.ci95_lo:.2f}, {pooled.ci95_hi:.2f}]",
            va="center", ha="right", fontsize=fs(4.8), color=RED)

    ax.set_yticks(list(y) + [-1.18])
    ax.set_yticklabels(list(sub.range) + ["pooled"], fontsize=fs(5.0))
    ax.set_ylim(-1.9, len(sub) - 0.3)
    ax.set_xlim(-0.2, 1.6)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("\u0394PCE (complementary \u2212 homotypic, pp)")
    panel_letter(ax, letter)


def _panel_msec_runs(ax, df: pd.DataFrame):
    """Per run: verified / rejected / not observed out of 100 structures."""
    kept = df.kept.to_numpy()
    seen = df.seen.to_numpy()
    rejected = seen - kept
    missing = 100 - seen
    y = np.arange(len(df))[::-1]
    verified_col, rejected_col, missing_col = BLUE, "#C9CFDA", "#EEF1F6"

    ax.set_axisbelow(True)
    ax.grid(axis="x", color="0.90", lw=0.4, linestyle=(0, (2, 2)))
    for yy, k, r, m in zip(y, kept, rejected, missing):
        ax.barh(yy, k, color=verified_col, height=0.56, edgecolor="white", lw=0.5)
        ax.barh(yy, r, left=k, color=rejected_col, height=0.56,
                edgecolor="white", lw=0.5)
        ax.barh(yy, m, left=k + r, color=missing_col, height=0.56,
                edgecolor="white", lw=0.5)
        ax.text(k / 2, yy, f"{k}", ha="center", va="center", color="white",
                fontsize=fs(4.6), fontweight="normal")
        ax.text(k + r / 2, yy, f"{r}", ha="center", va="center", color="#3D4655",
                fontsize=fs(4.4))
        if m:
            ax.text(101.5, yy, f"{m}", va="center", fontsize=fs(4.2), color="#7A8494")

    mean_kept = float(np.mean(kept))
    ax.axvline(mean_kept, color=BLUE, lw=0.6, linestyle=(0, (3, 2)), zorder=2)
    ax.text(mean_kept + 1.2, len(df) + 0.02, f"mean {mean_kept:.0f}",
            ha="left", va="bottom", fontsize=fs(4.2), color=BLUE, zorder=5,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.9))

    ax.set_yticks(y)
    ax.set_yticklabels([str(i + 1) for i in range(len(df))], fontsize=fs(4.6))
    ax.set_ylabel("Replicate")
    ax.set_xlim(0, 110)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Structures per replicate (n = 100)")
    ax.set_ylim(-0.6, len(df) + 0.45)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    from matplotlib.patches import Patch
    handles = [Patch(facecolor=verified_col, edgecolor="none", label="Verified"),
               Patch(facecolor=rejected_col, edgecolor="none", label="Rejected"),
               Patch(facecolor=missing_col, edgecolor="none", label="Not observed")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.00),
              ncol=3, frameon=False, fontsize=fs(4.4), handlelength=0.9,
              columnspacing=0.9, handletextpad=0.35, borderaxespad=0.0)
    panel_letter(ax, "a", weight="normal")


def _panel_msec_conclusion(ax, carbazole, aryl_s, arene=None, tetra=None,
                           pool=None):
    """Design-relevant classes: filled = recommended, open = candidate pool."""
    series = [("Carbazole", carbazole), ("Thioether", aryl_s)]
    if arene is not None:
        series.append(("Arene", arene))
    if tetra is not None:
        series.append(("Tetra-\nsubstituted C", tetra))
    data = np.array([list(v) for _, v in series], dtype=bool)
    pool_data = np.array(pool, dtype=bool) if pool else None
    ncols, nrun = data.shape
    x = np.arange(ncols)
    offsets = (-0.16, 0.16)

    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.92", lw=0.4, linestyle=(0, (2, 2)))
    for j in range(ncols):
        for i in range(nrun):
            rec_on = bool(data[j, i])
            ax.plot(x[j] + offsets[0], -i, "o", ms=3.4,
                    mfc=BLUE if rec_on else "white",
                    mec=BLUE if rec_on else "0.72", mew=0.6, zorder=3)
            if pool_data is not None:
                pool_on = bool(pool_data[j, i])
                ax.plot(x[j] + offsets[1], -i, "o", ms=3.4, mfc="none",
                        mec=BLUE if pool_on else "0.78", mew=0.6, zorder=3)
        rec_n = int(data[j].sum())
        ax.text(x[j] + offsets[0], 0.42, f"{rec_n}/{nrun}",
                ha="center", va="bottom", fontsize=fs(4.0),
                color=BLUE if rec_n == nrun else "0.40")
        if pool_data is not None:
            pool_n = int(pool_data[j].sum())
            ax.text(x[j] + offsets[1], 0.42, f"{pool_n}/{nrun}",
                    ha="center", va="bottom", fontsize=fs(4.0),
                    color=BLUE if pool_n == nrun else "0.45")

    ax.set_xticks(x)
    ax.set_xticklabels([name for name, _ in series], fontsize=fs(4.6))
    ax.set_yticks([-i for i in range(nrun)])
    ax.set_yticklabels([str(i + 1) for i in range(nrun)], fontsize=fs(4.4))
    ax.set_ylabel("Replicate")
    ax.set_xlim(-0.5, ncols - 0.5)
    ax.set_ylim(-nrun + 0.55, 0.95)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", ms=3.4, color=BLUE,
                      label="Recommended"),
               Line2D([], [], marker="o", ls="", ms=3.4, mfc="none",
                      mec=BLUE, label="Pool")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.06),
              ncol=2, frameon=False, fontsize=fs(4.2), handletextpad=0.25,
              columnspacing=1.0, borderaxespad=0.0)
    panel_letter(ax, "b", weight="normal")


def figure_generalization(gen: dict) -> None:
    global _SUB
    _SUB = DIR_GENERALIZATION
    plt = _setup_plot_style()
    fig, ax = plt.subplots(figsize=(3.4, 2.5), constrained_layout=True)
    _panel_profile(ax, gen["oof"], gen["agg"])
    save_figure(fig, "generalization.png")


def figure_mechanism() -> None:
    global _SUB
    _SUB = DIR_MECHANISM
    plt = _setup_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.7), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.0, 1.05]})
    fig.get_layout_engine().set(w_pad=0.07, h_pad=0.02)
    _panel_bins(axes[0, 0], "HBA_total", [3, 4], "a", "HBA_total bin",
                ["4", "6", "8", "9", "12", "15"], show_legend=True)
    _panel_bins(axes[0, 1], "HOMO_avg", [3], "b", "HOMO_avg bin (eV)",
                ["\u22128.2", "\u22126.0", "\u22125.6", "\u22125.3",
                 "\u22125.15", "\u22124.9"])
    _panel_bins(axes[1, 0], "Vol_ratio", [3], "c", "Vol_ratio bin",
                ["0.4", "0.7", "1.0", "1.3", "1.5", "2.0"])
    _panel_bins(axes[1, 1], "HeteroSym", [1], "d", "HeteroSym", ["0", "1"])
    save_figure(fig, "mechanism.png")


def figure_complementarity() -> None:
    """Complementary vs homotypic PCE difference (formerly mechanism panel D)."""
    global _SUB
    _SUB = DIR_MECHANISM
    plt = _setup_plot_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.7), constrained_layout=True)
    _panel_homotypic(ax, "")
    save_figure(fig, "complementarity.png")


NAVY = "#2C4E6E"
ACCENT = "#C0513B"
GREY = "#8C9196"
TEAL = "#4F8A8B"
BAND_OUTER = "#F0F2F5"
BAND_INNER = "#E2E6EB"


def _panel_partner(ax, rank_meta: dict, partner: pd.DataFrame, letter: str = "A"):
    """Ranked partner predictions (Pareto curve); the selected partner in color."""
    d = partner.sort_values("pred", ascending=False).reset_index(drop=True)
    rank = np.arange(1, len(d) + 1)
    ax.plot(rank, d.pred, color=NAVY, lw=0.7, marker="o", ms=2.4,
            mfc=NAVY, mec="white", mew=0.25, zorder=2)
    top = float(d.pred.iloc[0])
    ax.plot(1, top, "o", ms=5.0, color=ACCENT, zorder=3)
    ax.annotate(f"4PABCz {top:.2f}", (1, top), xytext=(-7, 0),
                textcoords="offset points", va="center", ha="right",
                fontsize=fs(4.8), color=ACCENT)
    for pos in (2, 3):
        val = float(d.pred.iloc[pos - 1])
        suffix = "nd" if pos == 2 else "rd"
        ax.annotate(f"{pos}{suffix} {val:.2f}", (pos, val), xytext=(-7, 0),
                    textcoords="offset points", va="center", ha="right",
                    fontsize=fs(4.2), color=GREY)
    ax.set_xlim(len(d) + 1, 0)
    ax.set_ylim(20.2, top + 0.45)
    ax.set_xticks([])
    ax.set_yticks([20.5, 21.0, 21.5, 22.0])
    ax.set_xlabel("Partners (worst \u2192 best)")
    ax.set_ylabel("Predicted PCE (%)")
    ax.grid(axis="y", color="0.95", lw=0.4)
    panel_letter(ax, letter)


def _panel_device(ax, letter: str = "B"):
    """Measured PCE within the 1.67 eV co-SAM subset."""
    _, exp, _ = load_tables()
    mask = (exp.Bandgap.between(1.65, 1.69)
            & (exp.MACl_additive == 1)
            & (exp.Mixture == 1))
    lib = exp.PCE[mask].to_numpy()
    p5, p95 = np.percentile(lib, [5, 95])
    q1, q3 = np.percentile(lib, [25, 75])
    ax.axvspan(p5, p95, color=BAND_OUTER, lw=0, zorder=0)
    ax.axvspan(q1, q3, color=BAND_INNER, lw=0, zorder=0)

    rows = [("Median", float(np.median(lib)), GREY),
            ("MeS-PhPACz", SINGLE_PCE["MeS-PhPACz"], TEAL),
            ("4PABCz", SINGLE_PCE["4PABCz"], TEAL),
            ("Max", float(lib.max()), GREY),
            ("Co-SAM", CHAMPION["pce"], ACCENT)]
    for y, (name, value, col) in enumerate(rows):
        ax.plot(value, y, "o", ms=4.2, color=col, zorder=3)
        ax.text(value + 0.12, y, f"{value:.2f}", va="center",
                fontsize=fs(4.6), color=col)
    ax.text((p5 + p95) / 2, len(rows) - 0.45, "library 5\u201395%",
            ha="center", va="bottom", fontsize=fs(4.2), color=GREY)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=fs(4.6))
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlim(p5 - 0.5, max(p95, float(lib.max()), CHAMPION["pce"]) + 0.5)
    ax.set_xlabel("Measured PCE (%)")
    ax.grid(axis="x", color="0.96", lw=0.4)
    panel_letter(ax, letter)


def figure_ranking(rank_meta: dict, partner: pd.DataFrame) -> None:
    global _SUB
    _SUB = DIR_RANKING
    plt = _setup_plot_style()
    fig, ax = plt.subplots(figsize=(3.3, 2.7), constrained_layout=True)
    _panel_partner(ax, rank_meta, partner, "")
    save_figure(fig, "ranking.png")


def figure_device() -> None:
    global _SUB
    _SUB = DIR_RANKING
    plt = _setup_plot_style()
    fig, ax = plt.subplots(figsize=(3.1, 2.7), constrained_layout=True)
    _panel_device(ax, "")
    save_figure(fig, "device.png")


def run_msec_figure() -> None:
    global _SUB
    _SUB = DIR_MSEC
    """Reproducibility figure, built from msec/msec_repeat.csv alone."""
    csv = _sub(DIR_MSEC) / "msec_repeat.csv"
    if not csv.exists():
        print("  msec figure skipped: experiments/msec/msec_repeat.csv not found")
        return
    df = pd.read_csv(csv, encoding="utf-8-sig")
    if "mode" in df.columns:
        df = df[df["mode"] == "constrained"].reset_index(drop=True)
    needed = {"run", "kept", "seen", "carbazole", "aryl_s", "arene", "tetra",
              "pool_carbazole", "pool_aryl_s", "pool_arene", "pool_tetra"}
    missing = sorted(needed - set(df.columns))
    if missing or df.empty:
        print(f"  msec figure skipped: msec_repeat.csv unusable "
              f"(missing {missing}, {len(df)} constrained rows)")
        return
    carbazole = df["carbazole"].astype(bool).tolist()
    aryl_s = df["aryl_s"].astype(bool).tolist()
    arene = df["arene"].astype(bool).tolist()
    tetra = df["tetra"].astype(bool).tolist()
    pool = [df[col].astype(bool).tolist()
            for col in ("pool_carbazole", "pool_aryl_s", "pool_arene", "pool_tetra")]
    print(f"  msec: {len(df)} constrained runs")

    plt = _setup_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.75), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.40, 1.00]})
    _panel_msec_runs(axes[0], df)
    _panel_msec_conclusion(axes[1], carbazole, aryl_s, arene, tetra, pool)
    save_figure(fig, "msec.png")


# Unified runner
def _prepare_dirs() -> None:
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    for _name in DIRS:
        _sub(_name)


def run_all(name: str = "all", include_msec: bool = False) -> None:
    """Run one experiment ('generalization', 'mechanism', 'ranking', 'msec') or all."""
    t0 = time.time()
    _prepare_dirs()
    print(f"Output folder: {EXP_DIR}")

    global _SUB

    if name in ("all", "generalization"):
        dataset = run_dataset_structure()
        gen = run_generalization()
        _SUB = DIR_GENERALIZATION
        _write_csv(dataset, "dataset_structure.csv")
        _write_csv(gen["agg"], "generalization.csv")
        figure_generalization(gen)
    if name in ("all", "mechanism"):
        bins = run_shap_windows()
        hom = run_homotypic()
        _SUB = DIR_MECHANISM
        _write_csv(bins, "rule_bins.csv")
        _write_csv(hom, "homotypic_control.csv")
        figure_mechanism()
        figure_complementarity()
    if name in ("all", "ranking"):
        rules = run_descriptor_rules()
        rank = run_partner_ranking()
        _SUB = DIR_RANKING
        _write_csv(rank["partner"], "partner_ranking.csv")
        _write_csv(rules, "rule_support.csv")
        figure_ranking(rank["meta"], rank["partner"])
        figure_device()
    if name in ("all", "msec"):
        if include_msec:
            run_msec_repeat()
        run_msec_figure()

    print("\n" + "=" * 72)
    print(f"output: {EXP_DIR}  ({_fmt_seconds(t0)})")
    for folder in DIRS:
        target = EXP_DIR / folder
        files = sorted(target.glob("*")) if target.is_dir() else []
        if files:
            names = ", ".join(item.name for item in files)
            print(f"  {folder:<15} {len(files)} file(s): {names}")

if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:                                           # noqa: BLE001
        pass

    run_all(RUN_ONLY, include_msec=RUN_MSEC)
