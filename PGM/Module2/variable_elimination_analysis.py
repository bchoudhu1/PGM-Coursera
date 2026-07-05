#Variable elimination
import time
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination
from pgmpy.models import DiscreteBayesianNetwork


# Medical diagnosis network for performance analysis
medical_model = DiscreteBayesianNetwork(
    [
        ("Age", "CoronaryDisease"),
        ("Smoking", "CoronaryDisease"),
        ("CoronaryDisease", "ChestPain"),
        ("CoronaryDisease", "ShortnessOfBreath"),
        ("CoronaryDisease", "Fatigue"),
    ]
)

# Age distribution (30% elderly patients)
age_cpd = TabularCPD(
    variable="Age",
    variable_card=2,
    values=[[0.7],   # Younger
            [0.3]],  # Elderly
)

# Smoking distribution (25% smokers)
smoking_cpd = TabularCPD(
    variable="Smoking",
    variable_card=2,
    values=[[0.75],  # Non-smoker
            [0.25]], # Smoker
)

# Coronary disease depends on age and smoking
# Column order corresponds to:
# Age=0, Smoking=0 | Age=0, Smoking=1 | Age=1, Smoking=0 | Age=1, Smoking=1
coronary_cpd = TabularCPD(
    variable="CoronaryDisease",
    variable_card=2,
    values=[
        [0.95, 0.85, 0.90, 0.60],  # No disease
        [0.05, 0.15, 0.10, 0.40],  # Disease present
    ],
    evidence=["Age", "Smoking"],
    evidence_card=[2, 2],
)

# Chest pain depends on coronary disease
chest_pain_cpd = TabularCPD(
    variable="ChestPain",
    variable_card=2,
    values=[
        [0.90, 0.25],  # No chest pain
        [0.10, 0.75],  # Chest pain
    ],
    evidence=["CoronaryDisease"],
    evidence_card=[2],
)

# Shortness of breath depends on coronary disease
shortness_breath_cpd = TabularCPD(
    variable="ShortnessOfBreath",
    variable_card=2,
    values=[
        [0.85, 0.30],  # No shortness of breath
        [0.15, 0.70],  # Shortness of breath
    ],
    evidence=["CoronaryDisease"],
    evidence_card=[2],
)

# Fatigue depends on coronary disease
fatigue_cpd = TabularCPD(
    variable="Fatigue",
    variable_card=2,
    values=[
        [0.80, 0.35],  # No fatigue
        [0.20, 0.65],  # Fatigue
    ],
    evidence=["CoronaryDisease"],
    evidence_card=[2],
)

# Add CPDs to the model
medical_model.add_cpds(
    age_cpd,
    smoking_cpd,
    coronary_cpd,
    chest_pain_cpd,
    shortness_breath_cpd,
    fatigue_cpd,
)

# Validate the model
print("Model is valid:", medical_model.check_model())

# Print nodes and edges
print("Nodes:", list(medical_model.nodes()))
print("Edges:", list(medical_model.edges()))

# Run inference
inference_engine = VariableElimination(medical_model)

# Marginal probability of CoronaryDisease
start_time = time.perf_counter()
marginal_disease = inference_engine.query(variables=["CoronaryDisease"])
computation_time = time.perf_counter() - start_time

print(f"\nComputation time: {computation_time:.4f} seconds")
print("\nMarginal probability of CoronaryDisease:")
print(marginal_disease)

# Conditional probability given chest pain
start_time = time.perf_counter()
evidence_query = inference_engine.query(
    variables=["CoronaryDisease"],
    evidence={"ChestPain": 1},
    show_progress=False,
)
computation_time = time.perf_counter() - start_time

print(f"\nComputation time with evidence: {computation_time:.4f} seconds")
print("\nCoronary disease probability given chest pain:")
print(evidence_query)