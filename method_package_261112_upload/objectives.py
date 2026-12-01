"""Active FP64 self-supervision and observability-adaptive supervision calculations."""
import torch

def observability_weights(radial_variance_km2):
    """TRAIN-only posterior variance -> reliability in [0.5,1]; no test quantiles."""
    score=-.5*torch.log1p(radial_variance_km2)
    lo,hi=torch.quantile(score,score.new_tensor([.05,.95]))
    return .5+.5*((score-lo)/(hi-lo)).clamp(0,1)

def view_consistency(distance,complementary_distances,teacher_distance,range_std,weights):
    """Clean full-view EMA target; compare full and complementary time views."""
    per=((distance-teacher_distance).square()+sum((d-teacher_distance).square() for d in complementary_distances))/3/range_std.square()
    return (weights*per).mean()

def layer_innovation_decorrelation(features,weights=None):
    """Penalize cross-correlation of one layer and the next layer's innovation.

    The published current checkpoint uses global unweighted moments. Pass
    reliability weights to enable the separately evaluated weighted variant.
    """
    before,after=features;innovation=after-before
    if weights is not None:
        probability=(weights/weights.sum())[:,None]
        before=before-(probability*before).sum(0)
        innovation=innovation-(probability*innovation).sum(0)
        a=before/torch.sqrt((probability*before.square()).sum(0)+1e-6)
        b=innovation/torch.sqrt((probability*innovation.square()).sum(0)+1e-6)
        return (a.T@(probability*b)).square().mean()
    before=before-before.mean(0);innovation=innovation-innovation.mean(0)
    a=before/torch.sqrt(before.square().mean(0)+1e-6)
    b=innovation/torch.sqrt(innovation.square().mean(0)+1e-6)
    return ((a.T@b)/len(a)).square().mean()
