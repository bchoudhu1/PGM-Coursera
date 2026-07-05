"""Medical Bayesian Network performance study

This script builds a moderately complex medical Bayesian network and compares
exact inference (VariableElimination) against approximate inference
(BeliefPropagation) across several evidence scenarios.

What it measures:
- Marginal probabilities for key diagnostic variables
- Runtime across repeated queries
- Peak memory usage per query
- Belief propagation convergence / status indicators
- Differences between exact and approximate outputs

Notes:
- A Bayesian network must be a DAG, so it cannot contain directed cycles.
  To make BeliefPropagation interesting, this model includes converging
  structures and shared-parent dependencies that induce loops in the factor
  graph / moralized graph.
- BeliefPropagation in pgmpy is exact only on trees; on loopy graphs it is an
  approximate message-passing method.
"""

from __future__ import annotations

import math
import statistics
import time
import tracemalloc
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import BeliefPropagation, VariableElimination
from pgmpy.models import DiscreteBayesianNetwork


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
#
# Structural idea:
#   Age, Smoking, Diabetes, Hypertension, and Cholesterol jointly influence
#   CoronaryDisease. CoronaryDisease then drives the symptoms.
#   Smoking also influences Hypertension, and Age influences Cholesterol.
#   The shared-parent structure creates loops in the factor graph, which is
#   helpful for comparing exact and approximate inference behavior.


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

    # Prior for age: 35% older patients in the population being modeled.
    age_cpd = TabularCPD(
        variable="Age",
        variable_card=2,
        values=[[0.65], [0.35]],
    )

    # Smoking prevalence: 22% smokers.
    smoking_cpd = TabularCPD(
        variable="Smoking",
        variable_card=2,
        values=[[0.78], [0.22]],
    )

    # Diabetes prevalence: 12%.
    diabetes_cpd = TabularCPD(
        variable="Diabetes",
        variable_card=2,
        values=[[0.88], [0.12]],
    )

    # Older patients are more likely to have high cholesterol.
    cholesterol_cpd = TabularCPD(
        variable="Cholesterol",
        variable_card=2,
        values=[
            [0.92, 0.65],  # Normal cholesterol
            [0.08, 0.35],  # High cholesterol
        ],
        evidence=["Age"],
        evidence_card=[2],
    )

    # Hypertension is affected by smoking and diabetes.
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
    # Column order in pgmpy follows the evidence variable ordering.
    # Evidence order below: Age, Smoking, Diabetes, Hypertension, Cholesterol.
    coronary_cpd = TabularCPD(
        variable="CoronaryDisease",
        variable_card=2,
        values=[
            # No coronary disease
            [0.99, 0.95, 0.92, 0.85, 0.94, 0.88, 0.80, 0.65,
             0.93, 0.86, 0.78, 0.60, 0.88, 0.76, 0.62, 0.35,
             0.90, 0.82, 0.70, 0.50, 0.84, 0.68, 0.52, 0.25,
             0.75, 0.58, 0.45, 0.22, 0.55, 0.40, 0.20, 0.10],
            # Coronary disease present
            [0.01, 0.05, 0.08, 0.15, 0.06, 0.12, 0.20, 0.35,
             0.07, 0.14, 0.22, 0.40, 0.12, 0.24, 0.38, 0.65,
             0.10, 0.18, 0.30, 0.50, 0.16, 0.32, 0.48, 0.75,
             0.25, 0.42, 0.55, 0.78, 0.45, 0.60, 0.80, 0.90],
        ],
        evidence=["Age", "Smoking", "Diabetes", "Hypertension", "Cholesterol"],
        evidence_card=[2, 2, 2, 2, 2],
    )

    # Symptoms depend on the disease state.
    chest_pain_cpd = TabularCPD(
        variable="ChestPain",
        variable_card=2,
        values=[
            [0.92, 0.25],  # No chest pain
            [0.08, 0.75],  # Chest pain
        ],
        evidence=["CoronaryDisease"],
        evidence_card=[2],
    )

    shortness_breath_cpd = TabularCPD(
        variable="ShortnessOfBreath",
        variable_card=2,
        values=[
            [0.88, 0.30],  # No shortness of breath
            [0.12, 0.70],  # Shortness of breath
        ],
        evidence=["CoronaryDisease"],
        evidence_card=[2],
    )

    fatigue_cpd = TabularCPD(
        variable="Fatigue",
        variable_card=2,
        values=[
            [0.82, 0.35],  # No fatigue
            [0.18, 0.65],  # Fatigue
        ],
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
# These scenarios represent increasing diagnostic complexity.
# 0 = no symptoms observed
# 1 = single symptom observed
# 2 = multiple symptoms observed
# 3 = symptoms plus risk factor evidence

EVIDENCE_SCENARIOS: Dict[str, Dict[str, int]] = {
    "No symptoms": {},
    "Single symptom (chest pain)": {"ChestPain": 1},
    "Multiple symptoms": {"ChestPain": 1, "ShortnessOfBreath": 1, "Fatigue": 1},
    "Symptoms + risk factors": {
        "ChestPain": 1,
        "ShortnessOfBreath": 1,
        "Fatigue": 1,
        "Smoking": 1,
        "Diabetes": 1,
    },
}

QUERY_VARS: Sequence[str] = ["CoronaryDisease", "Hypertension", "Cholesterol"]


# -----------------------------------------------------------------------------
# Monitoring helpers
# -----------------------------------------------------------------------------
@dataclass
class QueryResult:
    scenario: str
    algorithm: str
    query_var: str
    evidence: Dict[str, int]
    mean_time_s: float
    std_time_s: float
    mean_peak_mem_mb: float
    result_repr: str
    approx_l1_diff_vs_exact: Optional[float] = None
    convergence_note: Optional[str] = None


def _peak_memory_mb_for_callable(func, *args, **kwargs):
    """Measure peak memory usage in MB while running func."""
    tracemalloc.start()
    try:
        result = func(*args, **kwargs)
        current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    peak_mb = peak / (1024 * 1024)
    return result, peak_mb


def _time_and_memory(
    func,
    repeats: int = 5,
    *args,
    **kwargs,
):
    """Run a callable multiple times and return timing / memory stats."""
    times: List[float] = []
    memories: List[float] = []
    last_result = None

    for _ in range(repeats):
        start = time.perf_counter()
        last_result, peak_mb = _peak_memory_mb_for_callable(func, *args, **kwargs)
        elapsed = time.perf_counter() - start
        times.append(elapsed)
        memories.append(peak_mb)

    return {
        "result": last_result,
        "mean_time_s": statistics.mean(times),
        "std_time_s": statistics.pstdev(times) if len(times) > 1 else 0.0,
        "mean_peak_mem_mb": statistics.mean(memories),
        "all_times_s": times,
        "all_memories_mb": memories,
    }


# -----------------------------------------------------------------------------
# Inference helpers
# -----------------------------------------------------------------------------
def normalize_result(result) -> List[float]:
    """Convert pgmpy query output to a plain probability list."""
    values = getattr(result, "values", None)
    if values is None:
        raise TypeError(f"Unexpected result type: {type(result)}")
    return [float(x) for x in values]


def l1_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return float(sum(abs(x - y) for x, y in zip(a, b)))


def run_variable_elimination(model, variable: str, evidence: Dict[str, int]):
    inference = VariableElimination(model)
    return inference.query(variables=[variable], evidence=evidence, show_progress=False)


def run_belief_propagation(model, variable: str, evidence: Dict[str, int]):
    inference = BeliefPropagation(model)
    return inference.query(variables=[variable], evidence=evidence, show_progress=False)


def query_with_metrics(
    model,
    algorithm_name: str,
    variable: str,
    evidence: Dict[str, int],
    repeats: int = 5,
):
    """Execute one query repeatedly and collect timing, memory, and result."""
    if algorithm_name == "VariableElimination":
        runner = run_variable_elimination
    elif algorithm_name == "BeliefPropagation":
        runner = run_belief_propagation
    else:
        raise ValueError(f"Unknown algorithm: {algorithm_name}")

    return _time_and_memory(runner, repeats, model, variable, evidence)


# -----------------------------------------------------------------------------
# Main evaluation loop
# -----------------------------------------------------------------------------
def run_experiment(repeats: int = 5) -> Tuple[pd.DataFrame, pd.DataFrame]:
    model = build_medical_network()

    print("Model valid:", model.check_model())
    print("Nodes:", list(model.nodes()))
    print("Edges:", list(model.edges()))
    print("\nThis network is a DAG, but the shared-parent structure creates loops in the factor graph.")

    rows: List[QueryResult] = []

    # First compute exact results for all scenarios so we can compare BP against them.
    exact_cache: Dict[Tuple[str, str], List[float]] = {}

    for scenario_name, evidence in EVIDENCE_SCENARIOS.items():
        print(f"\n=== Scenario: {scenario_name} | Evidence: {evidence or '{}'} ===")
        for query_var in QUERY_VARS:
            # Exact inference
            exact_stats = query_with_metrics(
                model=model,
                algorithm_name="VariableElimination",
                variable=query_var,
                evidence=evidence,
                repeats=repeats,
            )
            exact_prob = normalize_result(exact_stats["result"])
            exact_cache[(scenario_name, query_var)] = exact_prob

            rows.append(
                QueryResult(
                    scenario=scenario_name,
                    algorithm="VariableElimination",
                    query_var=query_var,
                    evidence=dict(evidence),
                    mean_time_s=exact_stats["mean_time_s"],
                    std_time_s=exact_stats["std_time_s"],
                    mean_peak_mem_mb=exact_stats["mean_peak_mem_mb"],
                    result_repr=str(exact_prob),
                )
            )

            # Approximate inference via Belief Propagation
            try:
                bp_stats = query_with_metrics(
                    model=model,
                    algorithm_name="BeliefPropagation",
                    variable=query_var,
                    evidence=evidence,
                    repeats=repeats,
                )
                bp_prob = normalize_result(bp_stats["result"])
                dist = l1_distance(exact_prob, bp_prob)
                convergence_note = "Returned successfully"

                rows.append(
                    QueryResult(
                        scenario=scenario_name,
                        algorithm="BeliefPropagation",
                        query_var=query_var,
                        evidence=dict(evidence),
                        mean_time_s=bp_stats["mean_time_s"],
                        std_time_s=bp_stats["std_time_s"],
                        mean_peak_mem_mb=bp_stats["mean_peak_mem_mb"],
                        result_repr=str(bp_prob),
                        approx_l1_diff_vs_exact=dist,
                        convergence_note=convergence_note,
                    )
                )
            except Exception as exc:  # pragma: no cover - defensive guard
                rows.append(
                    QueryResult(
                        scenario=scenario_name,
                        algorithm="BeliefPropagation",
                        query_var=query_var,
                        evidence=dict(evidence),
                        mean_time_s=math.nan,
                        std_time_s=math.nan,
                        mean_peak_mem_mb=math.nan,
                        result_repr=f"ERROR: {exc}",
                        approx_l1_diff_vs_exact=None,
                        convergence_note=f"Failed: {exc}",
                    )
                )

    results_df = pd.DataFrame([r.__dict__ for r in rows])

    # Create a compact comparison table for the key diagnostic variable.
    comp_df = results_df.pivot_table(
        index=["scenario", "query_var"],
        columns="algorithm",
        values=["mean_time_s", "mean_peak_mem_mb", "approx_l1_diff_vs_exact"],
        aggfunc="first",
    )

    # Improve table readability when printed.
    results_df = results_df.sort_values(["scenario", "query_var", "algorithm"]).reset_index(drop=True)

    return results_df, comp_df


# -----------------------------------------------------------------------------
# Bottleneck analysis and recommendations
# -----------------------------------------------------------------------------
def summarize_bottlenecks(results_df: pd.DataFrame) -> None:
    """Print a lightweight performance interpretation."""

    print("\n\n================ PERFORMANCE SUMMARY ================")

    # Average over all scenarios and query variables.
    summary = (
        results_df.groupby("algorithm")
        .agg(
            mean_time_s=("mean_time_s", "mean"),
            mean_peak_mem_mb=("mean_peak_mem_mb", "mean"),
            mean_l1_diff=("approx_l1_diff_vs_exact", "mean"),
        )
        .reset_index()
    )
    print("\nAggregate metrics by algorithm:\n")
    print(summary.to_string(index=False))

    print("\nInterpretation notes:")
    print("- VariableElimination is exact, so it should be preferred when diagnostic accuracy is critical.")
    print("- BeliefPropagation is often faster on sparse / tree-like areas, but accuracy may drift on loopy graphs.")
    print("- Evidence on high-degree nodes such as ChestPain + ShortnessOfBreath + Fatigue + risk factors usually increases inference cost.")
    print("- Queries on CoronaryDisease are generally more expensive than leaf-node queries because the variable is central and heavily connected.")

    # Highlight where BP diverged most from exact inference.
    bp_rows = results_df[results_df["algorithm"] == "BeliefPropagation"].copy()
    if bp_rows["approx_l1_diff_vs_exact"].notna().any():
        worst = bp_rows.sort_values("approx_l1_diff_vs_exact", ascending=False).head(3)
        print("\nLargest BeliefPropagation deviations from exact inference:\n")
        print(worst[["scenario", "query_var", "approx_l1_diff_vs_exact", "convergence_note"]].to_string(index=False))

    print("\nDeployment guidance:")
    print("1) Use VariableElimination for offline validation, clinical reporting, or any setting where exact posteriors are required.")
    print("2) Use BeliefPropagation for interactive decision support when the network is sparse enough and approximate answers are acceptable.")
    print("3) Prefer exact inference when evidence is dense or when outputs will directly influence high-stakes medical decisions.")
    print("4) Prefer approximate inference for rapid triage dashboards, patient-facing explanations, or large-volume batch scoring.")


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------
def main():
    repeats = 7  # More repetitions gives more stable timing estimates.

    results_df, comp_df = run_experiment(repeats=repeats)

    # Make pandas display easier to read in console output.
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 50)
    pd.set_option("display.max_colwidth", 120)

    print("\n\n================ DETAILED RESULTS ================\n")
    print(results_df.to_string(index=False))

    print("\n\n================ COMPARISON TABLE ================\n")
    print(comp_df.to_string())

    summarize_bottlenecks(results_df)

    # Save outputs for reproducibility.
    results_df.to_csv("medical_bn_detailed_results.csv", index=False)
    comp_df.to_csv("medical_bn_comparison_table.csv")
    print("\nSaved: medical_bn_detailed_results.csv")
    print("Saved: medical_bn_comparison_table.csv")


if __name__ == "__main__":
    main()

# If the hospital adopts the recommended inference algorithm, continuous
# monitoring should be implemented to ensure the system remains reliable as
# patient volume increases.
#
# Key performance metrics to monitor include:
# - Query latency (average and 95th/99th percentile response times)
# - Throughput (queries processed per second)
# - Peak memory usage
# - Query failure and timeout rates
#
# These metrics provide early indicators of performance degradation.
#
# For BeliefPropagation, also monitor:
# - Convergence success rate
# - Average number of iterations to converge
# - Approximation accuracy by periodically comparing results with
#   VariableElimination using L1 or KL divergence.
#
# For VariableElimination, closely monitor:
# - Execution time
# - Memory consumption
#
# Monitoring data can be collected with minimal overhead using application
# logging, application performance monitoring (APM) tools, and system
# resource monitoring.
#
# Integrate these metrics into existing hospital dashboards, alerting
# systems, and analytics platforms to track performance trends over time.
#
# Configure threshold-based alerts to notify IT staff whenever latency,
# memory usage, convergence failures, or timeout rates exceed acceptable
# limits, enabling issues to be identified and resolved before they affect
# EHR integration, clinical decision support systems, or patient care.