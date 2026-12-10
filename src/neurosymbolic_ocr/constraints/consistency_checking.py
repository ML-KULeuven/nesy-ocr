from cpmpy import Model, SolverLookup


def check_constraints(constraints, assignment=None):
    """
    Cheapest possible consistency check for already-valued CPMpy constraints.

    This mutates CPMpy variable values directly and then evaluates each
    constraint with ``constraint.value()``. It does not solve or propagate.
    Constraints that are not fully determined evaluate to ``None`` and are not
    treated as inconsistent.
    """
    assignment = assignment or {}
    for var, value in assignment.items():
        var._value = value

    for constraint in constraints:
        if constraint.value() is False:
            return False

    return True


def ortools_presolve(constraints, assignment=None):
    """Return whether OR-Tools presolve does not prove the constraints inconsistent."""
    assignment = assignment or {}
    model = Model(list(constraints) + [var == value for var, value in assignment.items()])

    solver = SolverLookup.get("ortools", model)
    solver.solve(stop_after_presolve=True)

    return "UNSATISFIABLE" not in str(solver.status().exitstatus)


def ortools_presolve_prune_domains(constraints, assignment=None, variables=None):
    """
    Run OR-Tools presolve and return pruned domains for tightened variables.

    Domains are represented as interval bounds: ``[(lb1, ub1), ...]``.
    """
    assignment = assignment or {}
    model = Model(list(constraints) + [var == value for var, value in assignment.items()])

    solver = SolverLookup.get("ortools", model)
    solver.solve(
        stop_after_presolve=True,
        fill_tightened_domains_in_response=True,
    )

    if "UNSATISFIABLE" in str(solver.status().exitstatus):
        return False, {}

    if variables is None:
        variables = list(solver.user_vars)

    tightened = solver.ort_solver.ResponseProto().tightened_variables
    pruned_domains = {}

    for var in variables:
        ort_var = solver.solver_var(var)
        domain = list(tightened[ort_var.Index()].domain)
        intervals = list(zip(domain[::2], domain[1::2]))
        original = [(int(var.lb), int(var.ub))]

        if intervals != original:
            pruned_domains[var] = intervals

    return True, pruned_domains


def solve(constraints, assignment=None):
    assignment = assignment or {}
    model = Model(list(constraints) + [var == value for var, value in assignment.items()])

    if model.solve():
        return True
    else:
        return False
