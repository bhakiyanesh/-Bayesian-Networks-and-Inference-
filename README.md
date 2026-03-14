# -Bayesian-Networks-and-Inference-
# Aim 
To implement a Bayesian Network and perform inference (probability queries) using Python. 
# Problem Statement: 

Consider a simple Bayesian network for Burglary Alarm: 

 B = Burglary 

 E = Earthquake 

 A = Alarm 


 J = JohnCalls 


 M = MaryCalls 

Dependencies: 

 B and E influence A 

 A influences J and M 

We want to answer: 

What is the probability that there was a burglary given that both John and Mary 

called? 

# Algorithm: 

1. Define the structure of the Bayesian network (nodes and dependencies). 

2. Specify Conditional Probability Tables (CPTs) for each variable. 

3. Use inference algorithms (e.g., enumeration, variable elimination, or sampling) to 

compute posterior probabilities. 


4. Perform query: 

P(B∣J=True,M=True)P(B | J = True, M = True)P(B∣J=True,M=True) 

# Program: 
```C
pip install pgmpy 
from pgmpy.models import BayesianModel 
from pgmpy.factors.discrete import TabularCPD 
from pgmpy.inference import VariableElimination 
# 1. Define the model structure 
model = BayesianModel([ 
('B', 'A'), ('E', 'A'), 
('A', 'J'), ('A', 'M') 
]) 
# 2. Define CPTs 
cpd_b = TabularCPD('B', 2, [[0.001], [0.999]]) 
cpd_e = TabularCPD('E', 2, [[0.002], [0.998]]) 
cpd_a = TabularCPD('A', 2, 
[[0.95, 0.94, 0.29, 0.001],   # P(A=True) 
[0.05, 0.06, 0.71, 0.999]],  # P(A=False) 
evidence=['B', 'E'], 
evidence_card=[2, 2]) 
cpd_j = TabularCPD('J', 2, 
[[0.90, 0.05], [0.10, 0.95]], 
evidence=['A'], evidence_card=[2]) 
cpd_m = TabularCPD('M', 2, 
[[0.70, 0.01], [0.30, 0.99]], 
    evidence=['A'], evidence_card=[2]) 
# 3. Add to model 
model.add_cpds(cpd_b, cpd_e, cpd_a, cpd_j, cpd_m) 
model.check_model() 
# 4. Inference 
infer = VariableElimination(model) 
posterior = infer.query(variables=['B'], evidence={'J': 0, 'M': 0})  # 0=True, 1=False 
 
print(posterior)

```
# Output

 
# Result: 
The Bayesian Network was successfully constructed using pgmpy, and inference was 
performed to compute the probability of a burglary given evidence.
