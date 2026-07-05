#Assignment - 1 : Bayesian Network for modeling Risk of Coronary Artery Disease given symptoms and preconditions 
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

# ----------------------------
# Network initialization
# ----------------------------
medical_model = DiscreteBayesianNetwork([
    ('Age', 'CAD'),
    ('FamHist', 'CAD'),
    ('CAD', 'ShortBreath'),
    ('CAD', 'ChestPain')
])

# ----------------------------
# Define CPDs
# ----------------------------

# Prior probability of Age
# 0 = below 35, 1 = above 35
age_cpd = TabularCPD(
    variable='Age',
    variable_card=2,
    values=[[0.35],
            [0.65]]
)

# Prior probability of Family History
# 0 = no family history, 1 = at least one parent affected
famhist_cpd = TabularCPD(
    variable='FamHist',
    variable_card=2,
    values=[[0.25],
            [0.75]]
)

# CAD given Age and Family History
# Column order for evidence=['Age', 'FamHist']:
# (Age=0, FamHist=0), (Age=0, FamHist=1), (Age=1, FamHist=0), (Age=1, FamHist=1)
cad_cpd = TabularCPD(
    variable='CAD',
    variable_card=2,
    values=[
        [0.97, 0.85, 0.90, 0.60],  # No CAD
        [0.03, 0.15, 0.10, 0.40]   # CAD
    ],
    evidence=['Age', 'FamHist'],
    evidence_card=[2, 2]
)

# Shortness of Breath given CAD
shortbreath_cpd = TabularCPD(
    variable='ShortBreath',
    variable_card=2,
    values=[
        [0.90, 0.30],  # No ShortBreath
        [0.10, 0.70]   # ShortBreath
    ],
    evidence=['CAD'],
    evidence_card=[2]
)

# Chest Pain given CAD
chestpain_cpd = TabularCPD(
    variable='ChestPain',
    variable_card=2,
    values=[
        [0.80, 0.40],  # No ChestPain
        [0.20, 0.60]   # ChestPain
    ],
    evidence=['CAD'],
    evidence_card=[2]
)

# ----------------------------
# Add CPDs to the model
# ----------------------------
medical_model.add_cpds(
    age_cpd,
    famhist_cpd,
    cad_cpd,
    shortbreath_cpd,
    chestpain_cpd
)

# ----------------------------
# Validate the model
# ----------------------------
print("Model is valid:", medical_model.check_model())

# ----------------------------
# Print nodes and edges
# ----------------------------
print("Nodes:", medical_model.nodes())
print("Edges:", medical_model.edges())

# ----------------------------
# Run inference
# ----------------------------
inference = VariableElimination(medical_model)

# Probability of CAD given family history
prob_cad = inference.query(
    variables=['CAD'],
    evidence={'FamHist': 1}
)

print("\nProbability of CAD given family history:")
print(prob_cad)