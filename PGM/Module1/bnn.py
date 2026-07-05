#Build probabilistic graphical model
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination
import pandas as pd

# ----------------------------

# Network initialization

# ----------------------------
medical_model = DiscreteBayesianNetwork([
('Smoking', 'LungCancer'),
('LungCancer', 'Cough'),
('LungCancer', 'Fatigue')
])

# ----------------------------

# Define CPDs

# ----------------------------

# Prior probability of Smoking

smoking_cpd = TabularCPD(
variable='Smoking',
variable_card=2,
values=[[0.7],   # Not Smoking
[0.3]]   # Smoking
)

# Lung Cancer given Smoking
lung_cancer_cpd = TabularCPD(
variable='LungCancer',
variable_card=2,
values=[
[0.95, 0.80],  # No Cancer
[0.05, 0.20]   # Cancer
],
evidence=['Smoking'],
evidence_card=[2]
)

# Cough given Lung Cancer
cough_cpd = TabularCPD(
variable='Cough',
variable_card=2,
values=[
[0.90, 0.30],  # No Cough
[0.10, 0.70]   # Cough
],
evidence=['LungCancer'],
evidence_card=[2]
)

# Fatigue given Lung Cancer
fatigue_cpd = TabularCPD(
variable='Fatigue',
variable_card=2,
values=[
[0.80, 0.40],  # No Fatigue
[0.20, 0.60]   # Fatigue
],
evidence=['LungCancer'],
evidence_card=[2]
)

# ----------------------------

# Add CPDs to the model

# ----------------------------

medical_model.add_cpds(
smoking_cpd,
lung_cancer_cpd,
cough_cpd,
fatigue_cpd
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

# What is the probability of lung cancer for a smoker?

prob_cancer = inference.query(
variables=['LungCancer'],
evidence={'Smoking': 1}
)

print("\nProbability of Lung Cancer for a smoker:")
print(prob_cancer)
