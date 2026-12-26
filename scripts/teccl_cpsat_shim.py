#!/usr/bin/env python3
"""
Drop-in `gurobipy` Shim Backed by Unrestricted OR-Tools CP-SAT.

Allows running 100% UNMODIFIED official Microsoft TE-CCL (`third_party/TE-CCL`)
source code (`AllGatherFormulation`, `AStarFormulation`, `AllToAllFormulation`)
without a commercial Gurobi license or 2,000-variable size cap!

Usage:
    import teccl_cpsat_shim
    teccl_cpsat_shim.install()
    from teccl.solvers.allgather import AllGatherFormulation
    from teccl.solvers.allgather_astar import AStarFormulation
"""
import math
import numbers
import sys
import types
from ortools.sat.python import cp_model


class GRB:
    BINARY = 'B'
    INTEGER = 'I'
    CONTINUOUS = 'C'
    INFINITY = 1e12
    OPTIMAL = 2
    INFEASIBLE = 3
    TIME_LIMIT = 9
    MINIMIZE = 1
    MAXIMIZE = -1


class _MaxMinExpr:
    def __init__(self, kind, items):
        self.kind = kind  # 'max' or 'min'
        self.items = list(items)


def max_(items):
    return _MaxMinExpr('max', items)


def min_(items):
    return _MaxMinExpr('min', items)


class Var:
    __slots__ = ('_model', '_cp_var', 'VarName', 'varName', 'X', 'x', '_lb', '_ub', '_vtype')

    def __init__(self, model, cp_var, name, lb, ub, vtype):
        self._model = model
        self._cp_var = cp_var
        self.VarName = name
        self.varName = name
        self.X = 0.0
        self.x = 0.0
        self._lb = lb
        self._ub = ub
        self._vtype = vtype

    def __add__(self, other):
        return LinExpr([(1.0, self)]) + other

    def __radd__(self, other):
        return LinExpr([(1.0, self)]) + other

    def __sub__(self, other):
        return LinExpr([(1.0, self)]) - other

    def __rsub__(self, other):
        return LinExpr([], float(other) if isinstance(other, numbers.Real) else 0.0) - self

    def __mul__(self, other):
        if isinstance(other, numbers.Real):
            return LinExpr([(float(other), self)])
        return NotImplemented

    def __rmul__(self, other):
        return self.__mul__(other)

    def __neg__(self):
        return LinExpr([(-1.0, self)])

    def __le__(self, other):
        return _Constraint(self, '<=', other)

    def __ge__(self, other):
        return _Constraint(self, '>=', other)

    def __eq__(self, other):
        if isinstance(other, _MaxMinExpr):
            return _Constraint(self, '==', other)
        if other is None:
            return False
        return _Constraint(self, '==', other)

    def __hash__(self):
        return id(self)


class LinExpr:
    __slots__ = ('terms', 'const')

    def __init__(self, init=0.0, const=0.0):
        self.terms = []  # list of (float_coeff, Var)
        self.const = float(const)
        if isinstance(init, numbers.Real):
            self.const += float(init)
        elif isinstance(init, Var):
            self.terms.append((1.0, init))
        elif isinstance(init, LinExpr):
            self.terms.extend(init.terms)
            self.const += init.const
        elif isinstance(init, list):
            self.terms.extend(init)

    def add(self, expr, mult=1.0):
        mult = float(mult)
        if mult == 0.0:
            return
        if isinstance(expr, numbers.Real):
            self.const += float(expr) * mult
        elif isinstance(expr, Var):
            self.terms.append((mult, expr))
        elif isinstance(expr, LinExpr):
            for c, v in expr.terms:
                self.terms.append((c * mult, v))
            self.const += expr.const * mult

    def __add__(self, other):
        res = LinExpr(self)
        res.add(other, 1.0)
        return res

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        res = LinExpr(self)
        res.add(other, -1.0)
        return res

    def __rsub__(self, other):
        res = LinExpr(other)
        res.add(self, -1.0)
        return res

    def __mul__(self, other):
        if isinstance(other, numbers.Real):
            res = LinExpr(self.const * float(other))
            res.terms = [(c * float(other), v) for c, v in self.terms]
            return res
        return NotImplemented

    def __rmul__(self, other):
        return self.__mul__(other)

    def __le__(self, other):
        return _Constraint(self, '<=', other)

    def __ge__(self, other):
        return _Constraint(self, '>=', other)

    def __eq__(self, other):
        if other is None:
            return False
        return _Constraint(self, '==', other)


class _Constraint:
    __slots__ = ('lhs', 'sense', 'rhs')

    def __init__(self, lhs, sense, rhs):
        self.lhs = lhs
        self.sense = sense
        self.rhs = rhs


class _Params:
    def __init__(self):
        self.TimeLimit = 300.0
        self.FeasibilityTol = 1e-4
        self.IntFeasTol = 1e-4
        self.OptimalityTol = 1e-4
        self.OutputFlag = 0
        self.LogFile = ''
        self.LogToConsole = 0
        self.MIPGap = 1e-4
        self.MIPFocus = 1
        self.Crossover = -1
        self.Method = -1
        self.Heuristics = 0.3
        self.Threads = 4


class Model:
    def __init__(self, name='model'):
        self.ModelName = name
        self._cp = cp_model.CpModel()
        self._vars = []
        self.Params = _Params()
        self.Status = GRB.TIME_LIMIT
        self.SolCount = 0
        self.ObjVal = 0.0
        self.ObjBound = 0.0
        self._obj_expr = None
        self._obj_sense = GRB.MINIMIZE
        self._obj_scale = 10000

    def setParam(self, key, val):
        if hasattr(self.Params, key):
            setattr(self.Params, key, val)

    def update(self):
        pass

    def getVars(self):
        return list(self._vars)

    def addVar(self, lb=0.0, ub=GRB.INFINITY, obj=0.0, vtype=GRB.CONTINUOUS, name=''):
        # In official TE-CCL AllGather & AStar, all decision vars are 0..1 integer,
        # and aux_vars are 0..inf used in max_/min_ over 0..1 vars (so integer 0..100000 is exact!)
        lo = int(math.floor(lb)) if math.isfinite(lb) else -100000
        hi = int(math.ceil(ub)) if (math.isfinite(ub) and ub < 1e9) else 100000
        if vtype == GRB.BINARY or (lo == 0 and hi == 1):
            cp_v = self._cp.NewBoolVar(name or f'v_{len(self._vars)}')
        else:
            cp_v = self._cp.NewIntVar(lo, hi, name or f'v_{len(self._vars)}')
        v = Var(self, cp_v, name or f'v_{len(self._vars)}', lb, ub, vtype)
        self._vars.append(v)
        return v

    def _to_cp_expr_and_rhs(self, lhs, rhs):
        diff = LinExpr(lhs)
        diff.add(rhs, -1.0)
        # Merge duplicate variable references
        coeff_map = {}
        for c, v in diff.terms:
            coeff_map[v] = coeff_map.get(v, 0.0) + c
        # Check if all coefficients are integers (true for all TE-CCL AllGather/AStar constraints!)
        all_int = all(abs(c - round(c)) < 1e-6 for c in coeff_map.values())
        scale = 1 if all_int else 1000
        cp_terms = []
        for v, c in coeff_map.items():
            ic = int(round(c * scale))
            if ic != 0:
                cp_terms.append(ic * v._cp_var)
        # diff <= 0  <=>  sum(c * v) <= -const
        rhs_val = -diff.const * scale
        cp_lhs = sum(cp_terms) if cp_terms else 0
        return cp_lhs, rhs_val

    def addConstr(self, constr, name=''):
        if isinstance(constr, bool):
            if not constr:
                self._cp.Add(0 == 1)
            return
        lhs, sense, rhs = constr.lhs, constr.sense, constr.rhs
        # Handle aux == gp.max_(items) / gp.min_(items)
        if sense == '==' and isinstance(rhs, _MaxMinExpr):
            target = lhs._cp_var
            cp_items = [it._cp_var if isinstance(it, Var) else self._cp.NewConstant(int(round(it))) for it in rhs.items]
            if not cp_items:
                self._cp.Add(target == 0)
            elif rhs.kind == 'max':
                self._cp.AddMaxEquality(target, cp_items)
            else:
                self._cp.AddMinEquality(target, cp_items)
            return
        if sense == '==' and isinstance(lhs, _MaxMinExpr):
            target = rhs._cp_var
            cp_items = [it._cp_var if isinstance(it, Var) else self._cp.NewConstant(int(round(it))) for it in lhs.items]
            if not cp_items:
                self._cp.Add(target == 0)
            elif lhs.kind == 'max':
                self._cp.AddMaxEquality(target, cp_items)
            else:
                self._cp.AddMinEquality(target, cp_items)
            return

        cp_lhs, rhs_val = self._to_cp_expr_and_rhs(lhs, rhs)
        if sense == '<=':
            self._cp.Add(cp_lhs <= int(math.floor(rhs_val + 1e-6)))
        elif sense == '>=':
            self._cp.Add(cp_lhs >= int(math.ceil(rhs_val - 1e-6)))
        elif sense == '==':
            self._cp.Add(cp_lhs == int(round(rhs_val)))

    def setObjective(self, expr, sense=GRB.MINIMIZE):
        self._obj_expr = LinExpr(expr)
        self._obj_sense = sense
        coeff_map = {}
        for c, v in self._obj_expr.terms:
            coeff_map[v] = coeff_map.get(v, 0.0) + c
        # Scale float objective coefficients carefully to preserve precision while staying within int64
        max_abs = max((abs(c) for c in coeff_map.values()), default=1.0)
        scale = 10000.0 if max_abs < 1e7 else (100.0 if max_abs < 1e10 else 1.0)
        self._obj_scale = scale
        cp_terms = []
        for v, c in coeff_map.items():
            ic = int(round(c * scale))
            if ic != 0:
                cp_terms.append(ic * v._cp_var)
        cp_obj = sum(cp_terms) if cp_terms else 0
        if sense == GRB.MAXIMIZE:
            self._cp.Maximize(cp_obj)
        else:
            self._cp.Minimize(cp_obj)

    def optimize(self):
        solver = cp_model.CpSolver()
        # TE-CCL passes time_limit in hours in GurobiParams OR seconds in TimeLimit!
        tl = float(getattr(self.Params, 'TimeLimit', 300.0))
        solver.parameters.max_time_in_seconds = max(1.0, tl)
        solver.parameters.num_search_workers = int(getattr(self.Params, 'Threads', 4)) or 4
        solver.parameters.random_seed = 0
        st = solver.Solve(self._cp)
        if st == cp_model.OPTIMAL:
            self.Status = GRB.OPTIMAL
            self.SolCount = 1
        elif st == cp_model.FEASIBLE:
            self.Status = GRB.TIME_LIMIT
            self.SolCount = 1
        elif st == cp_model.INFEASIBLE:
            self.Status = GRB.INFEASIBLE
            self.SolCount = 0
        else:
            self.Status = GRB.TIME_LIMIT
            self.SolCount = 0

        if self.SolCount > 0:
            for v in self._vars:
                val = float(solver.Value(v._cp_var))
                v.X = val
                v.x = val
            const_off = self._obj_expr.const if self._obj_expr else 0.0
            self.ObjVal = solver.ObjectiveValue() / self._obj_scale + const_off
            self.ObjBound = solver.BestObjectiveBound() / self._obj_scale + const_off

    def computeIIS(self):
        pass

    def write(self, filename):
        pass

    def read(self, filename):
        pass


def install():
    """Register this CP-SAT shim as `gurobipy` in sys.modules before importing `teccl`."""
    mod = types.ModuleType('gurobipy')
    mod.GRB = GRB
    mod.Model = Model
    mod.LinExpr = LinExpr
    mod.Var = Var
    mod.max_ = max_
    mod.min_ = min_
    sys.modules['gurobipy'] = mod
    return mod
