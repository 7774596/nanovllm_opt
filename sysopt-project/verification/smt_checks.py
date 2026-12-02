"""Shared query and replay format for the CPU-only verification suite."""

from dataclasses import dataclass, field
from time import perf_counter_ns

import z3


@dataclass
class Check:
    id: str
    name: str
    premises: object
    query: object
    expected: str = "unsat"
    kind: str = "proof"
    witness: dict = field(default_factory=dict)
    minimize: tuple = ()
    check_premises: bool = True


def prove(id, name, premises, claim, *, check_premises=True):
    return Check(id, name, premises, z3.Not(claim), check_premises=check_premises)


def exists(id, name, premises, bad, witness, *, minimize=(), kind="mutation"):
    return Check(id, name, premises, bad, "sat", kind, witness, minimize)


def in_range(value, end):
    return z3.And(0 <= value, value < end)


def division(value, divisor, quotient, remainder):
    """Euclidean div/mod, expressed by a quotient-remainder witness."""
    return z3.And(divisor > 0, value == quotient * divisor + remainder,
                  in_range(remainder, divisor))


def ceil_division(value, divisor, quotient):
    """For positive value and divisor, exactly quotient = ceil(value/divisor)."""
    return z3.And(value > 0, divisor > 0,
                  (quotient - 1) * divisor < value, value <= quotient * divisor)


def _timed_check(solver):
    before = perf_counter_ns()
    status = solver.check()
    return str(status), (perf_counter_ns() - before) / 1e6


def _concrete(model, expr):
    value = model.eval(expr, model_completion=True)
    if z3.is_true(value) or z3.is_false(value):
        return z3.is_true(value)
    if z3.is_int_value(value):
        return value.as_long()
    return str(value)


def run(check, timeout_ms):
    solver = z3.Solver()
    solver.set(timeout=timeout_ms)
    solver.add(check.premises)
    result = {"id": check.id, "kind": check.kind, "name": check.name,
              "expected_status": check.expected}
    if check.expected == "unsat" and check.check_premises:
        # This rejects vacuous theorems with an inconsistent domain.
        premise_status, premise_time = _timed_check(solver)
        result.update(premise_status=premise_status, premise_time_ms=round(premise_time, 3))
    solver.add(check.query)
    result["smtlib2"] = solver.to_smt2()
    status, elapsed = _timed_check(solver)
    result.update(status=status, solver_time_ms=round(elapsed, 3),
                  passed=status == check.expected and result.get("premise_status", "sat") == "sat")
    if status == "unknown":
        result["reason_unknown"] = solver.reason_unknown()
    if status != "sat":
        return result
    model = solver.model()
    if check.minimize:
        # All objectives have an explicit nonnegative domain. Each search fixes
        # the earlier minima, followed by an independent no-smaller-model query.
        solver.push()
        fixed = []
        smaller = []
        for objective in check.minimize:
            low, high = 0, _concrete(model, objective)
            if not isinstance(high, int) or high < low:
                raise ValueError(f"{check.id} has an invalid minimization objective")
            while low < high:
                middle = (low + high) // 2
                solver.push()
                solver.add(objective <= middle)
                reduced, _ = _timed_check(solver)
                if reduced == "sat":
                    model = solver.model()
                    high = _concrete(model, objective)
                elif reduced == "unsat":
                    low = middle + 1
                else:
                    raise RuntimeError(f"{check.id} minimization: {solver.reason_unknown()}")
                solver.pop()
            smaller.append(z3.And(*fixed, objective < low))
            fixed.append(objective == low)
            solver.add(fixed[-1])
        if solver.check() != z3.sat:
            raise RuntimeError(f"{check.id} could not replay the minimized witness")
        model = solver.model()
        solver.pop()
        solver.add(z3.Or(*smaller))
        result["minimality_smtlib2"] = solver.to_smt2()
        minimality_status, minimality_time = _timed_check(solver)
        result.update(minimality_status=minimality_status,
                      minimality_time_ms=round(minimality_time, 3),
                      objective_order=[str(expr) for expr in check.minimize])
        result["passed"] &= minimality_status == "unsat"
    result["model"] = model.sexpr()
    result["counterexample"] = {name: _concrete(model, expr)
                                for name, expr in check.witness.items()}
    return result
