"""Loss aggregation shared by recipes; individual terms stay inspectable."""
import math


def weighted_loss(terms, weights=None):
    """Sum scalar losses with finite, non-negative weights (default one)."""
    weights = {} if weights is None else weights
    unknown = set(weights) - set(terms)
    if unknown:
        raise ValueError(f"Unknown loss terms: {sorted(unknown)}")
    if not terms:
        raise ValueError("At least one loss term is required.")
    result = None
    for name, loss in terms.items():
        weight = float(weights.get(name, 1.0))
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f"Invalid weight for {name}: {weight}")
        term = weight * loss
        result = term if result is None else result + term
    return result


LOSS_FORMULATIONS = {'mean':'Mean squared error', 'integral':'Domain/boundary integral (Monte Carlo)'}


def apply_problem_measures(problem,config):
    """Concrete box and obstacle-fluid measures; imported quadrature is not inferred."""
    from .geometry import fluid_spatial_measure
    lower,upper=getattr(config,'spatial_time_bounds',config.bounds)
    param_axes=getattr(config,'parametric_axes',())
    param_vol=math.prod(float(ax['max'])-float(ax['min']) for ax in param_axes) if param_axes else 1.
    spatial_measure=fluid_spatial_measure(config)
    if getattr(config,'is_3d',False):
        dx,dy,dz=upper[0]-lower[0],upper[1]-lower[1],upper[2]-lower[2]
        dt=(upper[3]-lower[3]) if config.is_time_dependent and len(lower)>=4 else 1.
        problem.measure=spatial_measure*dt*param_vol
        side_measures=dict(left=dy*dz*dt,right=dy*dz*dt,bottom=dx*dz*dt,top=dx*dz*dt,front=dx*dy*dt,back=dx*dy*dt,
                           initial=spatial_measure,sphere=4.*math.pi*getattr(config,'sphere_radius',.2)**2*dt)
    else:
        is_2d_time=bool(config.is_time_dependent and len(lower)>=3)
        dt=(upper[2]-lower[2]) if is_2d_time else (upper[1]-lower[1]) if config.is_time_dependent and len(lower)==2 else 1.
        problem.measure=spatial_measure*dt*param_vol
        if len(lower)==1:
            side_measures=dict.fromkeys(config.sides,1.)
        else:
            time_factor=dt if is_2d_time else 1.
            side_measures=dict(
                left=(upper[1]-lower[1])*time_factor,
                right=(upper[1]-lower[1])*time_factor,
                bottom=(upper[0]-lower[0])*time_factor,
                top=(upper[0]-lower[0])*time_factor,
            )
            if getattr(config,'has_obstacle',False):
                side_measures['cylinder']=2.*math.pi*float(getattr(config,'cylinder_radius',.05))*dt
        if config.is_time_dependent:side_measures['initial']=spatial_measure
    for condition in problem.constraints:
        side=condition.name.split(':',1)[0]
        condition.measure=side_measures.get(side,1.)*param_vol # Pressure gauge is a point penalty.
    return apply_boundary_identity(problem,config)


def validate_boundary_weights(weights):
    import re
    if not isinstance(weights,dict) or len(weights)>256 or any(
        not isinstance(name,str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_:-]{0,127}',name)
        or name in ('pde','total') or type(value) not in (int,float)
        or not math.isfinite(value) or not 1e-6<=value<=1e6
        for name,value in weights.items()):
        raise ValueError('Boundary coefficients must be named finite numbers between 1e-6 and 1e6.')


def apply_boundary_identity(problem,config):
    """Keep unit defaults compatible; guard changed manual coefficients on resume."""
    import json
    coefficients={name:float(config.bc_weights[name]) for name in config.constraint_names
                  if config.bc_weights.get(name,1.)!=1.}
    if coefficients:
        problem.data_identity=json.dumps(dict(source=problem.data_identity,boundary_coefficients=coefficients),sort_keys=True)
    return problem


def loss_record_keys(record,names,constraints):
    """Legacy raw-only records or complete per-constraint contribution records."""
    keys=set(record) if isinstance(record,dict) else set()
    return keys==set(names) or keys==set(names)|{'weighted:'+name for name in constraints}
