"""Medical Bayesian network performance study

This script compares exact inference with sampling-based inference across
multiple evidence scenarios.

It includes:
- A moderately complex medical Bayesian network
- VariableElimination for exact inference
- A custom evidence-conditioned Gibbs sampler (MCMC)
- Repeated timing and peak-memory measurement
- Accuracy comparison against exact inference
- Performance scaling and accuracy plots similar to the provided example
- A convergence plot showing the running MCMC estimate

Why custom Gibbs sampling?
- pgmpy's built-in GibbsSampling.sample() does not accept evidence directly.
- For this assignment, we want true MCMC with clamped evidence, so this script
  implements a simple Gibbs sampler that keeps evidence variables fixed.
"""

from __future__ import annotations

import math
import random
import statistics
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import pandas as pd
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination
from pgmpy.models import DiscreteBayesianNetwork


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
REPEATS_EXACT = 7
REPEATS_MCMC = 3
MCMC_SAMPLE_SIZES = [1000, 10000]
MCMC_BURN_IN = 500
MCMC_THINNING = 1
MCMC_SEED = 42
OUTPUT_DIR = Path("medical_bn_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

MAIN_QUERY_VAR = "CoronaryDisease"
PLOT_QUERY_VAR = MAIN_QUERY_VAR


# -----------------------------------------------------------------------------
# Model definition
# -----------------------------------------------------------------------------
# Variables:
#   Age: 0=Younger, 1=Older
#   Smoking: 0=No, 1=Yes
#   Diabetes: 0=No, 1=Yes
#   Hypertension: 0=No, 1=Yes
#   Cholesterol: 0=Normal, 1=High
#   CoronaryDisease: 0=Absent, 1=Present
#   ChestPain: 0=No, 1=Yes
#   ShortnessOfBreath: 0=No, 1=Yes
#   Fatigue: 0=No, 1=Yes


def build_medical_network() -> DiscreteBayesianNetwork:
    """Create a moderately complex medical Bayesian network."""

    model = DiscreteBayesianNetwork(
        [
            ("Age", "Cholesterol"),
            ("Age", "CoronaryDisease"),
            ("Smoking", "Hypertension"),
            ("Smoking", "CoronaryDisease"),
            ("Diabetes", "Hypertension"),
            ("Diabetes", "CoronaryDisease"),
            ("Hypertension", "CoronaryDisease"),
            ("Cholesterol", "CoronaryDisease"),
            ("CoronaryDisease", "ChestPain"),
            ("CoronaryDisease", "ShortnessOfBreath"),
            ("CoronaryDisease", "Fatigue"),
        ]
    )

    # Priors.
    age_cpd = TabularCPD("Age", 2, [[0.65], [0.35]])
    smoking_cpd = TabularCPD("Smoking", 2, [[0.78], [0.22]])
    diabetes_cpd = TabularCPD("Diabetes", 2, [[0.88], [0.12]])

    # Age influences cholesterol.
    cholesterol_cpd = TabularCPD(
        variable="Cholesterol",
        variable_card=2,
        values=[
            [0.92, 0.65],  # Normal
            [0.08, 0.35],  # High
        ],
        evidence=["Age"],
        evidence_card=[2],
    )

    # Smoking and diabetes influence hypertension.
    hypertension_cpd = TabularCPD(
        variable="Hypertension",
        variable_card=2,
        values=[
            [0.93, 0.82, 0.70, 0.50],  # No hypertension
            [0.07, 0.18, 0.30, 0.50],  # Hypertension
        ],
        evidence=["Smoking", "Diabetes"],
        evidence_card=[2, 2],
    )

    # Coronary disease depends on multiple risk factors.
    # Evidence order: Age, Smoking, Diabetes, Hypertension, Cholesterol
    coronary_cpd = TabularCPD(
        variable="CoronaryDisease",
        variable_card=2,
        values=[
            [
                0.99, 0.95, 0.92, 0.85, 0.94, 0.88, 0.80, 0.65,
                0.93, 0.86, 0.78, 0.60, 0.88, 0.76, 0.62, 0.35,
                0.90, 0.82, 0.70, 0.50, 0.84, 0.68, 0.52, 0.25,
                0.75, 0.58, 0.45, 0.22, 0.55, 0.40, 0.20, 0.10,
            ],
            [
                0.01, 0.05, 0.08, 0.15, 0.06, 0.12, 0.20, 0.35,
                0.07, 0.14, 0.22, 0.40, 0.12, 0.24, 0.38, 0.65,
                0.10, 0.18, 0.30, 0.50, 0.16, 0.32, 0.48, 0.75,
                0.25, 0.42, 0.55, 0.78, 0.45, 0.60, 0.80, 0.90,
            ],
        ],
        evidence=["Age", "Smoking", "Diabetes", "Hypertension", "Cholesterol"],
        evidence_card=[2, 2, 2, 2, 2],
    )

    # Symptoms depend on disease state.
    chest_pain_cpd = TabularCPD(
        variable="ChestPain",
        variable_card=2,
        values=[[0.92, 0.25], [0.08, 0.75]],
        evidence=["CoronaryDisease"],
        evidence_card=[2],
    )
    shortness_breath_cpd = TabularCPD(
        variable="ShortnessOfBreath",
        variable_card=2,
        values=[[0.88, 0.30], [0.12, 0.70]],
        evidence=["CoronaryDisease"],
        evidence_card=[2],
    )
    fatigue_cpd = TabularCPD(
        variable="Fatigue",
        variable_card=2,
        values=[[0.82, 0.35], [0.18, 0.65]],
        evidence=["CoronaryDisease"],
        evidence_card=[2],
    )

    model.add_cpds(
        age_cpd,
        smoking_cpd,
        diabetes_cpd,
        cholesterol_cpd,
        hypertension_cpd,
        coronary_cpd,
        chest_pain_cpd,
        shortness_breath_cpd,
        fatigue_cpd,
    )

    if not model.check_model():
        raise ValueError("The Bayesian network failed validation.")

    return model


# -----------------------------------------------------------------------------
# Evidence scenarios
# -----------------------------------------------------------------------------
EVIDENCE_SCENARIOS: Dict[str, Dict[str, int]] = {
    "No symptoms": {},
    "Single symptom": {"ChestPain": 1},
    "Multiple symptoms": {"ChestPain": 1, "ShortnessOfBreath": 1, "Fatigue": 1},
    "Symptoms + risk factors": {
        "ChestPain": 1,
        "ShortnessOfBreath": 1,
        "Fatigue": 1,
        "Smoking": 1,
        "Diabetes": 1,
    },
}
EVIDENCE_ORDER = list(EVIDENCE_SCENARIOS.keys())
QUERY_VARS: Sequence[str] = [PLOT_QUERY_VAR, "Hypertension", "Cholesterol"]


# -----------------------------------------------------------------------------
# Result containers
# -----------------------------------------------------------------------------
@dataclass
class DetailedResult:
    scenario: str
    algorithm: str
    query_var: str
    sample_size: int
    mean_time_s: float
    std_time_s: float
    mean_peak_mem_mb: float
    p_present: float
    exact_p_present: float
    l1_error: float
    kl_divergence: float
    note: str


@dataclass
class PlotSummary:
    scenario: str
    exact_time_s: float
    exact_p_present: float
    mcmc_time_1k_s: float
    mcmc_time_10k_s: float
    mcmc_p_1k: float
    mcmc_p_10k: float
    l1_error_1k: float
    l1_error_10k: float
    kl_1k: float
    kl_10k: float


# -----------------------------------------------------------------------------
# Metrics helpers
# -----------------------------------------------------------------------------
def _peak_memory_mb_for_callable(func, *args, **kwargs):
    """Measure peak memory usage in MB while running a callable."""
    tracemalloc.start()
    try:
        result = func(*args, **kwargs)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, peak / (1024 * 1024)


def _time_and_memory(func, repeats: int, *args, **kwargs):
    """Run a callable multiple times and return average timing / memory stats."""
    times: List[float] = []
    memories: List[float] = []
    last_result = None

    for _ in range(repeats):
        start = time.perf_counter()
        last_result, peak_mb = _peak_memory_mb_for_callable(func, *args, **kwargs)
        times.append(time.perf_counter() - start)
        memories.append(peak_mb)

    return {
        "result": last_result,
        "mean_time_s": statistics.mean(times),
        "std_time_s": statistics.pstdev(times) if len(times) > 1 else 0.0,
        "mean_peak_mem_mb": statistics.mean(memories),
    }


# -----------------------------------------------------------------------------
# Inference helpers
# -----------------------------------------------------------------------------
def normalize_result(result) -> List[float]:
    """Convert a pgmpy query object to [P(0), P(1)]."""
    values = getattr(result, "values", None)
    if values is None:
        raise TypeError(f"Unexpected result type: {type(result)}")
    return [float(x) for x in values]


def l1_distance(p: Sequence[float], q: Sequence[float]) -> float:
    return float(sum(abs(a - b) for a, b in zip(p, q)))


def kl_divergence(p: Sequence[float], q: Sequence[float], eps: float = 1e-12) -> float:
    """Compute KL(P || Q) for a binary distribution."""
    total = 0.0
    for pi, qi in zip(p, q):
        pi = max(float(pi), eps)
        qi = max(float(qi), eps)
        total += pi * math.log(pi / qi)
    return float(total)


def exact_query(model, variable: str, evidence: Dict[str, int]):
    inference = VariableElimination(model)
    return inference.query(variables=[variable], evidence=evidence, show_progress=False)


def _cpd_probability(cpd: TabularCPD, variable_state: int, state_dict: Dict[str, int]) -> float:
    """Read P(variable=state | parents) from a TabularCPD."""
    index = [variable_state]
    for parent in cpd.get_evidence():
        index.append(int(state_dict[parent]))
    return float(cpd.values[tuple(index)])


def _conditional_distribution(model: DiscreteBayesianNetwork, var: str, state: Dict[str, int]) -> List[float]:
    """Compute P(var | Markov blanket) up to a normalization constant."""
    cpd_var = model.get_cpds(var)
    probs: List[float] = []

    for candidate in [0, 1]:
        temp_state = dict(state)
        temp_state[var] = candidate

        # Local CPD for the variable itself.
        prob = _cpd_probability(cpd_var, candidate, temp_state)

        # Children likelihood terms.
        for child in model.get_children(var):
            child_cpd = model.get_cpds(child)
            child_state = int(temp_state[child])
            prob *= _cpd_probability(child_cpd, child_state, temp_state)

        probs.append(prob)

    total = sum(probs)
    if total <= 0 or not math.isfinite(total):
        return [0.5, 0.5]
    return [p / total for p in probs]


def gibbs_sample_evidence(
    model: DiscreteBayesianNetwork,
    query_var: str,
    evidence: Dict[str, int],
    sample_size: int,
    burn_in: int = MCMC_BURN_IN,
    thinning: int = MCMC_THINNING,
    seed: int = MCMC_SEED,
):
    """Evidence-conditioned Gibbs sampler returning query samples and probabilities."""
    rng = random.Random(seed)
    variables = list(model.nodes())
    hidden_vars = [v for v in variables if v not in evidence]

    # Random initial state consistent with evidence.
    state: Dict[str, int] = {}
    for var in variables:
        if var in evidence:
            state[var] = int(evidence[var])
        else:
            state[var] = rng.randint(0, 1)

    query_draws: List[int] = []
    collected_rows: List[Dict[str, int]] = []
    total_iters = burn_in + sample_size * thinning

    for iteration in range(total_iters):
        for var in hidden_vars:
            cond = _conditional_distribution(model, var, state)
            u = rng.random()
            state[var] = 0 if u < cond[0] else 1

        if iteration >= burn_in and ((iteration - burn_in) % thinning == 0):
            query_draws.append(int(state[query_var]))
            collected_rows.append({query_var: int(state[query_var])})

    samples_df = pd.DataFrame(collected_rows)
    probs = (
        samples_df[query_var]
        .value_counts(normalize=True)
        .sort_index()
        .reindex([0, 1], fill_value=0)
        .astype(float)
        .values
    )

    return probs, samples_df


def timed_exact(model, variable: str, evidence: Dict[str, int], repeats: int = REPEATS_EXACT):
    return _time_and_memory(exact_query, repeats, model, variable, evidence)


def timed_gibbs(model, variable: str, evidence: Dict[str, int], sample_size: int, repeats: int = REPEATS_MCMC):
    return _time_and_memory(gibbs_sample_evidence, repeats, model, variable, evidence, sample_size)


# -----------------------------------------------------------------------------
# Experiment runner
# -----------------------------------------------------------------------------
def run_experiment():
    model = build_medical_network()
    print("Model valid:", model.check_model())
    print("Nodes:", list(model.nodes()))
    print("Edges:", list(model.edges()))
    print()

    detailed_rows: List[DetailedResult] = []
    plot_rows: List[PlotSummary] = []
    convergence_cache: Dict[Tuple[str, int], pd.DataFrame] = {}

    for scenario_name in EVIDENCE_ORDER:
        evidence = EVIDENCE_SCENARIOS[scenario_name]
        print(f"=== Scenario: {scenario_name} | Evidence: {evidence or '{}'} ===")

        # Exact baseline on the main plot variable.
        exact_stats = timed_exact(model, PLOT_QUERY_VAR, evidence)
        exact_p = normalize_result(exact_stats["result"])
        exact_present = float(exact_p[1])

        detailed_rows.append(
            DetailedResult(
                scenario=scenario_name,
                algorithm="Exact",
                query_var=PLOT_QUERY_VAR,
                sample_size=0,
                mean_time_s=exact_stats["mean_time_s"],
                std_time_s=exact_stats["std_time_s"],
                mean_peak_mem_mb=exact_stats["mean_peak_mem_mb"],
                p_present=exact_present,
                exact_p_present=exact_present,
                l1_error=0.0,
                kl_divergence=0.0,
                note="VariableElimination",
            )
        )

        # Additional exact queries for the other diagnostic variables.
        for query_var in [v for v in QUERY_VARS if v != PLOT_QUERY_VAR]:
            stats = timed_exact(model, query_var, evidence)
            probs = normalize_result(stats["result"])
            detailed_rows.append(
                DetailedResult(
                    scenario=scenario_name,
                    algorithm="Exact",
                    query_var=query_var,
                    sample_size=0,
                    mean_time_s=stats["mean_time_s"],
                    std_time_s=stats["std_time_s"],
                    mean_peak_mem_mb=stats["mean_peak_mem_mb"],
                    p_present=float(probs[1]),
                    exact_p_present=float(probs[1]),
                    l1_error=0.0,
                    kl_divergence=0.0,
                    note="VariableElimination",
                )
            )

        # MCMC sampling for the plot variable at two sample sizes.
        mcmc_results: Dict[int, Tuple[float, float, float, float, pd.DataFrame]] = {}
        for sample_size in MCMC_SAMPLE_SIZES:
            gibbs_stats = timed_gibbs(model, PLOT_QUERY_VAR, evidence, sample_size)
            gibbs_probs, samples_df = gibbs_sample_evidence(
                model=model,
                query_var=PLOT_QUERY_VAR,
                evidence=evidence,
                sample_size=sample_size,
                burn_in=MCMC_BURN_IN,
                thinning=MCMC_THINNING,
                seed=MCMC_SEED,
            )
            convergence_cache[(scenario_name, sample_size)] = samples_df

            l1_err = l1_distance(exact_p, gibbs_probs)
            kl_err = kl_divergence(exact_p, gibbs_probs)

            detailed_rows.append(
                DetailedResult(
                    scenario=scenario_name,
                    algorithm=f"MCMC_{sample_size}",
                    query_var=PLOT_QUERY_VAR,
                    sample_size=sample_size,
                    mean_time_s=gibbs_stats["mean_time_s"],
                    std_time_s=gibbs_stats["std_time_s"],
                    mean_peak_mem_mb=gibbs_stats["mean_peak_mem_mb"],
                    p_present=float(gibbs_probs[1]),
                    exact_p_present=exact_present,
                    l1_error=l1_err,
                    kl_divergence=kl_err,
                    note=f"Gibbs sampling, burn_in={MCMC_BURN_IN}, thinning={MCMC_THINNING}",
                )
            )

            mcmc_results[sample_size] = (
                gibbs_stats["mean_time_s"],
                float(gibbs_probs[1]),
                l1_err,
                kl_err,
                samples_df,
            )

        plot_rows.append(
            PlotSummary(
                scenario=scenario_name,
                exact_time_s=float(exact_stats["mean_time_s"]),
                exact_p_present=exact_present,
                mcmc_time_1k_s=float(mcmc_results[1000][0]),
                mcmc_time_10k_s=float(mcmc_results[10000][0]),
                mcmc_p_1k=float(mcmc_results[1000][1]),
                mcmc_p_10k=float(mcmc_results[10000][1]),
                l1_error_1k=float(mcmc_results[1000][2]),
                l1_error_10k=float(mcmc_results[10000][2]),
                kl_1k=float(mcmc_results[1000][3]),
                kl_10k=float(mcmc_results[10000][3]),
            )
        )

    results_df = pd.DataFrame([row.__dict__ for row in detailed_rows])
    plot_df = pd.DataFrame([row.__dict__ for row in plot_rows])

    return model, results_df, plot_df, convergence_cache


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------
def plot_performance_scaling(plot_df: pd.DataFrame) -> None:
    """Performance scaling plot: exact vs sampling at two sample sizes."""
    fig, ax = plt.subplots(figsize=(12, 5))

    x = list(range(len(EVIDENCE_ORDER)))
    ax.plot(x, plot_df["exact_time_s"].tolist(), marker="o", linewidth=2, label="Exact (Variable Elimination)")
    ax.plot(x, plot_df["mcmc_time_1k_s"].tolist(), marker="s", linewidth=2, label="Sampling (1K samples)")
    ax.plot(x, plot_df["mcmc_time_10k_s"].tolist(), marker="^", linewidth=2, label="Sampling (10K samples)")

    ax.set_xticks(x)
    ax.set_xticklabels(EVIDENCE_ORDER, rotation=20, ha="right")
    ax.set_ylabel("Computation Time (seconds)")
    ax.set_title("Performance Scaling: Exact vs Sampling")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "performance_scaling_exact_vs_sampling.png", dpi=150)
    plt.close(fig)


def plot_accuracy_comparison(plot_df: pd.DataFrame) -> None:
    """Accuracy plot: posterior probability of the main variable."""
    fig, ax = plt.subplots(figsize=(12, 5))

    x = list(range(len(EVIDENCE_ORDER)))
    ax.plot(x, plot_df["exact_p_present"].tolist(), marker="o", linewidth=2, label="Exact Results")
    ax.plot(x, plot_df["mcmc_p_1k"].tolist(), marker="s", linewidth=2, label="Sampling (1K samples)")
    ax.plot(x, plot_df["mcmc_p_10k"].tolist(), marker="^", linewidth=2, label="Sampling (10K samples)")

    ax.set_xticks(x)
    ax.set_xticklabels(EVIDENCE_ORDER, rotation=20, ha="right")
    ax.set_ylabel(f"P({PLOT_QUERY_VAR}=1)")
    ax.set_title("Accuracy Comparison: Exact vs Sampling")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "accuracy_comparison_exact_vs_sampling.png", dpi=150)
    plt.close(fig)


def plot_mcmc_convergence(model: DiscreteBayesianNetwork, convergence_cache: Dict[Tuple[str, int], pd.DataFrame]) -> None:
    """Plot a running estimate for the most informative scenario."""
    scenario = "Symptoms + risk factors"
    sample_size = 10000

    # Recompute the exact posterior for the selected scenario.
    exact = exact_query(model, PLOT_QUERY_VAR, EVIDENCE_SCENARIOS[scenario])
    exact_present = float(normalize_result(exact)[1])

    samples_df = convergence_cache[(scenario, sample_size)]
    values = samples_df[PLOT_QUERY_VAR].astype(int).to_numpy()

    running: List[float] = []
    total = 0.0
    for i, v in enumerate(values, start=1):
        total += v
        running.append(total / i)

    if len(running) > 2500:
        running = running[:2500]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(range(1, len(running) + 1), running, linewidth=2, label="Running MCMC estimate")
    ax.axhline(exact_present, linestyle="--", linewidth=2, label="Exact posterior")
    ax.set_xlabel("Number of samples")
    ax.set_ylabel(f"P({PLOT_QUERY_VAR}=1)")
    ax.set_title(f"MCMC Convergence: {scenario} ({sample_size:,} samples)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "mcmc_convergence_main_scenario.png", dpi=150)
    plt.close(fig)


# -----------------------------------------------------------------------------
# Reporting
# -----------------------------------------------------------------------------
def print_tables(results_df: pd.DataFrame, plot_df: pd.DataFrame) -> None:
    pd.set_option("display.width", 180)
    pd.set_option("display.max_columns", 80)
    pd.set_option("display.max_colwidth", 140)

    print("\n================ DETAILED RESULTS ================\n")
    print(results_df.to_string(index=False))

    print("\n================ PLOT SUMMARY ================\n")
    print(plot_df.to_string(index=False))


def summarize_bottlenecks(results_df: pd.DataFrame, plot_df: pd.DataFrame) -> None:
    print("\n================ PERFORMANCE SUMMARY ================\n")

    aggregate = (
        results_df.groupby("algorithm")
        .agg(
            mean_time_s=("mean_time_s", "mean"),
            mean_peak_mem_mb=("mean_peak_mem_mb", "mean"),
            mean_l1_error=("l1_error", "mean"),
            mean_kl_divergence=("kl_divergence", "mean"),
        )
        .reset_index()
    )
    print(aggregate.to_string(index=False))

    print("\nInterpretation notes:")
    print("- Exact inference is the most accurate but can become slower as evidence and connectivity increase.")
    print("- Gibbs sampling becomes more accurate with more samples, but runtime increases accordingly.")
    print("- The convergence plot helps you judge whether the sampling chain has stabilized.")
    print("- Dense symptom and risk-factor evidence can make approximate methods easier to compare because the posterior becomes more peaked.")

    print("\nLowest MCMC error rows:\n")
    mcmc_rows = results_df[results_df["algorithm"].str.startswith("MCMC_")].copy()
    print(
        mcmc_rows.sort_values(["l1_error", "kl_divergence"])
        [["scenario", "algorithm", "p_present", "exact_p_present", "l1_error", "kl_divergence", "mean_time_s"]]
        .head(6)
        .to_string(index=False)
    )

    print("\nDeployment guidance:")
    print("1) Use VariableElimination when exact probabilities are required.")
    print("2) Use 1K-sample Gibbs sampling for fast exploratory triage.")
    print("3) Use 10K-sample Gibbs sampling when you want better accuracy and can afford more runtime.")
    print("4) Monitor convergence before using MCMC outputs in a live clinical workflow.")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main() -> None:
    model, results_df, plot_df, convergence_cache = run_experiment()

    print("Model validation passed.")
    print("Nodes:", list(model.nodes()))
    print("Edges:", list(model.edges()))

    print_tables(results_df, plot_df)
    summarize_bottlenecks(results_df, plot_df)

    # Create plots like the examples shown.
    plot_performance_scaling(plot_df)
    plot_accuracy_comparison(plot_df)
    plot_mcmc_convergence(model, convergence_cache)

    # Save outputs.
    results_csv = OUTPUT_DIR / "detailed_results.csv"
    plot_csv = OUTPUT_DIR / "plot_summary.csv"
    results_df.to_csv(results_csv, index=False)
    plot_df.to_csv(plot_csv, index=False)

    print(f"\nSaved: {results_csv}")
    print(f"Saved: {plot_csv}")
    print(f"Saved plots under: {OUTPUT_DIR.resolve()}")
    print(f"- {OUTPUT_DIR / 'performance_scaling_exact_vs_sampling.png'}")
    print(f"- {OUTPUT_DIR / 'accuracy_comparison_exact_vs_sampling.png'}")
    print(f"- {OUTPUT_DIR / 'mcmc_convergence_main_scenario.png'}")


if __name__ == "__main__":
    main()
