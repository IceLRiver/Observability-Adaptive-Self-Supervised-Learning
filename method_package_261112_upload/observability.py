"""Original method's finite-prior geometric observability calculation.

core.variances uses a FP64 finite-difference orbital Jacobian, projected and
noise-whitened LOS sensitivities, and the information summed over observation
moments. It returns whole-arc and 38 triple-wise posterior radial variances.
True TRAIN states are privileged offline inputs; not predictor inputs.
"""
from core import pos,variances
from objectives import observability_weights
__all__=['pos','variances','observability_weights']
