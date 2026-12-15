"""Optional bounded, resumable Bayesian search with fold-isolated preprocessing."""

import itertools
import math
from typing import Any, Iterable

from nil._classical_common import positive_int, unwrap
from nil.runtime import require


def _space(space):
    if not isinstance(space, dict) or not space:
        raise ValueError("Provide a nonempty parameter-space mapping")
    for name, spec in space.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Parameter names must be nonempty strings")
        if isinstance(spec, list):
            if not spec or any(type(item) not in {str, int, float, bool, type(None)} or isinstance(item, float) and not math.isfinite(item) for item in spec):
                raise ValueError("Categorical choices must be nonempty JSON scalar lists")
        elif isinstance(spec, dict):
            if spec.get("type") not in {"int", "float"} or set(spec) - {"type", "low", "high", "log", "step"}:
                raise ValueError("Numeric spaces use type, low, high, log and optional step")
            low, high = spec.get("low"), spec.get("high")
            if type(low) not in {int, float} or type(high) not in {int, float} or not math.isfinite(low) or not math.isfinite(high) or low > high:
                raise ValueError("Numeric bounds must be finite and ordered")
            if type(spec.get("log", False)) is not bool:
                raise ValueError("log must be a boolean")
            if spec.get("log") and (low <= 0 or "step" in spec):
                raise ValueError("Log spaces need positive bounds and cannot specify step")
            if "step" in spec and (type(spec["step"]) not in {int, float} or not math.isfinite(spec["step"]) or spec["step"] <= 0):
                raise ValueError("step must be positive and finite")
            if spec["type"] == "int" and any(type(spec[key]) is not int for key in ("low", "high", *(["step"] if "step" in spec else []))):
                raise ValueError("Integer spaces need integer bounds and step")
        else:
            raise ValueError("Each parameter needs categorical choices or a numeric specification")


def _grid_points(space: dict[str, Any], limit: int) -> list[dict[str, Any]]:
    """Enumerate a deterministic grid bounded by the explicit candidate budget."""
    positive_int(limit, "limit")
    _space(space)
    cardinalities: dict[str, int] = {}
    for name, spec in space.items():
        if isinstance(spec, list):
            cardinalities[name] = len(spec)
            continue
        low, high = spec["low"], spec["high"]
        if spec.get("log"):
            cardinalities[name] = 1 if limit == 1 else limit
        elif "step" in spec:
            # Establish the budget before constructing potentially enormous ranges.
            ratio = (high - low) / spec["step"]
            if not math.isfinite(ratio) or ratio >= limit:
                raise ValueError("Grid exceeds max_trials; narrow it or raise the explicit budget")
            cardinalities[name] = int(math.floor(ratio)) + 1
        elif limit == 1:
            cardinalities[name] = 1
        else:
            cardinalities[name] = limit
    total = 1
    for count in cardinalities.values():
        if count > limit // total:
            raise ValueError("Grid exceeds max_trials; narrow it or raise the explicit budget")
        total *= count

    values: dict[str, list[Any]] = {}
    for name, spec in space.items():
        if isinstance(spec, list):
            values[name] = list(spec)
            continue
        low, high = spec["low"], spec["high"]
        integer = spec["type"] == "int"
        if spec.get("log"):
            if limit == 1:
                points = [low]
            else:
                ratio = (high / low) ** (1 / (limit - 1))
                points = [low * ratio ** index for index in range(limit)]
        elif "step" in spec:
            count = cardinalities[name] - 1
            points = [low + index * spec["step"] for index in range(count + 1)]
        elif limit == 1:
            points = [low]
        else:
            step = (high - low) / (limit - 1)
            points = [low + index * step for index in range(limit)]
        if integer:
            points = sorted({int(round(point)) for point in points})
        values[name] = points
    return [dict(zip(values, combination)) for combination in itertools.product(*values.values())]


def pareto_front(records: Iterable[dict[str, Any]], objectives: dict[str, str]) -> list[dict[str, Any]]:
    """Return non-dominated records for declared {'metric': 'max'|'min'} objectives."""
    if not isinstance(objectives, dict) or not objectives:
        raise ValueError("Provide a nonempty mapping of objective names to 'max' or 'min'")
    for metric, direction in objectives.items():
        if not isinstance(metric, str) or not metric or direction not in {"max", "min"}:
            raise ValueError("Objective directions must be 'max' or 'min'")
    items = list(records)
    if not items:
        raise ValueError("Provide at least one candidate record")
    vectors: list[tuple[float, ...]] = []
    for item in items:
        scores = item.get("scores", item)
        if not isinstance(scores, dict):
            raise TypeError("Each candidate record must be a mapping or contain a 'scores' mapping")
        vector = []
        for metric, direction in objectives.items():
            if metric not in scores:
                raise ValueError(f"Candidate missing objective {metric!r}")
            value = scores[metric]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Objective {metric!r} must be finite")
            vector.append(float(value) if direction == "max" else -float(value))
        vectors.append(tuple(vector))
    front = []
    for index, candidate in enumerate(vectors):
        dominated = any(
            other_index != index
            and all(other >= current for other, current in zip(other_vec, candidate))
            and any(other > current for other, current in zip(other_vec, candidate))
            for other_index, other_vec in enumerate(vectors)
        )
        if not dominated:
            front.append(items[index])
    return front


def multi_objective(
    estimator: Any,
    features: Any,
    targets: Any,
    space: dict[str, Any],
    *,
    scoring: dict[str, Any] | list[str] | tuple[str, ...],
    directions: dict[str, str] | None = None,
    method: str = "random",
    max_trials: int = 10,
    cv: Any = 3,
    groups: Any = None,
    sample_weight: Any = None,
    seed: int = 0,
    split_method: str | None = None,
    gap: int = 0,
    n_jobs: int = 1,
    max_fits: int = 100,
) -> dict[str, Any]:
    """Budgeted multi-objective candidate search returning the non-dominated Pareto front."""
    from nil.validation import SearchFailed, _plan, _scorers, cross_validate

    estimator = unwrap(estimator)
    positive_int(max_trials, "max_trials")
    positive_int(max_fits, "max_fits")
    plan = _plan(estimator, features, targets, cv, groups, split_method, seed, gap, max_fits)
    scorers = _scorers(estimator, scoring, targets)
    if len(scorers) < 2:
        raise ValueError("multi_objective requires at least two scoring metrics")
    objectives = {name: "max" for name in scorers} if directions is None else dict(directions)
    if set(objectives) != set(scorers) or any(v not in {"max", "min"} for v in objectives.values()):
        raise ValueError("directions must map every scorer name to 'max' or 'min'")

    selection = require("sklearn.model_selection", "classical")
    base = require("sklearn.base", "classical")
    if method == "grid":
        _space(space)
        grid = selection.ParameterGrid(space)
        try:
            candidate_count = len(grid)
        except OverflowError as error:
            raise ValueError("Grid exceeds max_trials; narrow it or raise the explicit budget") from error
        if candidate_count > max_trials:
            raise ValueError("Grid exceeds max_trials; narrow it or raise the explicit budget")
        candidates = list(grid)
    elif method == "random":
        candidates = list(selection.ParameterSampler(space, n_iter=max_trials, random_state=seed))
    else:
        raise ValueError("Choose grid or random for multi_objective search")
    if len(candidates) * len(plan) > max_fits:
        raise ValueError("Multi-objective search exceeds max_fits")

    trials = []
    completed = []
    for number, parameters in enumerate(candidates):
        try:
            model = base.clone(estimator).set_params(**parameters)
            result = cross_validate(
                model, features, targets, cv=plan, groups=groups,
                sample_weight=sample_weight, scoring=scorers, seed=seed,
                n_jobs=n_jobs, max_fits=max_fits,
            )
            scores = {name: result.summary[name]["mean"] for name in scorers}
            record = {"number": number, "params": parameters, "status": "completed", "scores": scores, "folds": result.folds}
            trials.append(record)
            completed.append(record)
        except Exception as error:
            if isinstance(error, (MemoryError, RecursionError)):
                raise
            trials.append({"number": number, "params": parameters, "status": "failed", "error": str(error)})
    if not completed:
        raise SearchFailed(trials)
    return {
        "objectives": objectives,
        "trials": trials,
        "pareto": pareto_front(completed, objectives),
        "fit_count": len(candidates) * len(plan),
    }


def bayesian(
    estimator: Any,
    features: Any,
    targets: Any,
    space: dict[str, Any],
    *,
    max_trials: int = 10,
    cv: Any = 3,
    scoring: Any = None,
    groups: Any = None,
    sample_weight: Any = None,
    seed: int = 0,
    split_method: str | None = None,
    gap: int = 0,
    max_fits: int = 100,
    output_dir: str | Any = "./nil_runs",
    storage: str | None = None,
    study_name: str = "nil-search",
    pruner: str | None = None,
) -> Any:
    """TPE search; max_trials is a total persisted attempt budget, including failures.

    One caller owns a study's trial budget. Database persistence supports restart;
    this API does not promise a global quota across simultaneous worker processes.
    """
    from nil.validation import _plan, _scorers, cross_validate, SearchResult, SearchFailed
    estimator = unwrap(estimator)
    positive_int(max_trials, "max_trials")
    positive_int(max_fits, "max_fits")
    if pruner not in {None, "median"}:
        raise ValueError("pruner must be None or 'median'")
    _space(space)
    plan = _plan(estimator, features, targets, cv, groups, split_method, seed, gap, max_fits)
    if max_trials * len(plan) + 1 > max_fits:
        raise ValueError("Bayesian search plus final refit exceeds max_fits")
    scorers = _scorers(estimator, scoring, targets)
    if len(scorers) != 1:
        raise ValueError("Tuning requires one explicit selection metric")
    if not isinstance(study_name, str) or not study_name or len(study_name) > 100:
        raise ValueError("study_name must have 1 to 100 characters")
    joblib = require("joblib", "classical")
    optuna = require("optuna", "search")
    # Bind persisted trials to exact inputs, weights, folds, estimator and score.
    # Changing any of these creates a different study rather than mixing results.
    versions = (require("sklearn", "classical").__version__,
                require("numpy", "classical").__version__, optuna.__version__)
    from nil import __version__
    fingerprint = joblib.hash(("nil-tpe-v1", __version__, estimator, features, targets, groups,
                              sample_weight, plan, space, scorers, seed, versions))
    name = study_name + "-" + fingerprint
    optuna_pruner = optuna.pruners.MedianPruner(n_startup_trials=2) if pruner == "median" else optuna.pruners.NopPruner()
    study = optuna.create_study(storage=storage, study_name=name, direction="maximize",
                              sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=2),
                              pruner=optuna_pruner, load_if_exists=storage is not None)
    base = require("sklearn.base", "classical")
    metric = next(iter(scorers))

    class TrialFailed(Exception):
        pass

    def objective(trial):
        parameters = {}
        for key, spec in space.items():
            if isinstance(spec, list):
                parameters[key] = trial.suggest_categorical(key, spec)
            else:
                options = {key: value for key, value in spec.items() if key != "type"}
                suggest = trial.suggest_int if spec["type"] == "int" else trial.suggest_float
                parameters[key] = suggest(key, **options)
        try:
            model = base.clone(estimator).set_params(**parameters)
            if pruner is None:
                result = cross_validate(model, features, targets, cv=plan, groups=groups,
                    sample_weight=sample_weight, scoring=scorers, n_jobs=1, max_fits=max_fits)
                trial.set_user_attr("folds", result.folds)
                return result.summary[metric]["mean"]
            fold_records, fold_scores = [], []
            for step, fold in enumerate(plan):
                partial = cross_validate(model, features, targets, cv=[fold], groups=groups,
                    sample_weight=sample_weight, scoring=scorers, n_jobs=1, max_fits=max_fits)
                fold_records.extend(partial.folds)
                fold_scores.append(partial.summary[metric]["mean"])
                trial.report(sum(fold_scores) / len(fold_scores), step)
                if step + 1 < len(plan) and trial.should_prune():
                    trial.set_user_attr("folds", fold_records)
                    raise optuna.TrialPruned()
            trial.set_user_attr("folds", fold_records)
            return sum(fold_scores) / len(fold_scores)
        except optuna.TrialPruned:
            raise
        except Exception as error:
            if isinstance(error, (MemoryError, RecursionError)):
                raise
            trial.set_user_attr("error", str(error))
            raise TrialFailed(str(error)) from error

    existing = study.get_trials(deepcopy=False)
    if len(existing) > max_trials:
        raise ValueError("Persisted study already exceeds the requested total max_trials")
    remaining = max_trials - len(existing)
    if remaining:
        study.optimize(objective, n_trials=remaining, n_jobs=1, catch=(TrialFailed,))
    trials = [{"number": trial.number, "params": trial.params,
               "status": {"COMPLETE": "completed", "FAIL": "failed", "PRUNED": "pruned"}.get(trial.state.name, trial.state.name.lower()),
               "score": trial.value, **trial.user_attrs} for trial in study.get_trials(deepcopy=False)]
    if not any(item["status"] == "completed" for item in trials):
        raise SearchFailed(trials)
    from nil.classical import fit
    fitted = fit(base.clone(estimator).set_params(**study.best_params), features, targets,
                 sample_weight=sample_weight, output_dir=output_dir, name="bayesian-search")
    fitted.run.event("search.completed", {"method": "bayesian", "study_name": name,
                                         "metric": metric, "best_score": study.best_value,
                                         "best_params": study.best_params})
    return SearchResult(fitted, study.best_params, study.best_value, metric, trials, name)


def distributed_search(
    estimator: Any,
    features: Any,
    targets: Any,
    space: dict[str, Any],
    *,
    storage: str | Any,
    max_trials: int = 10,
    cv: Any = 3,
    scoring: Any = None,
    groups: Any = None,
    sample_weight: Any = None,
    seed: int = 0,
    split_method: str | None = None,
    gap: int = 0,
    max_fits: int = 100,
    method: str = "random",
    directions: dict[str, str] | None = None,
) -> Any:
    """A shared SQLite tuning ledger; every worker must supply the same workload.

    ``method='random'`` uses index-seeded deterministic candidates; ``method='grid'``
    enumerates the explicit grid. Multiple scorers are persisted per trial and
    exposed through ``search.pareto()``. Use
    ``search.run(...cv_plan=search.cv_plan, scoring=search.scoring)`` in each
    process. Scores are selected from persisted trials; final refitting is explicit.
    Expired attempts consume their budget and are never silently repeated.
    """
    from nil.validation import _plan,_scorers
    from nil._distributed_search import DistributedSearch
    estimator=unwrap(estimator); positive_int(max_trials,'max_trials'); positive_int(max_fits,'max_fits')
    if method not in {"random", "grid"}:
        raise ValueError("Choose random or grid distributed search")
    _space(space)
    plan=_plan(estimator,features,targets,cv,groups,split_method,seed,gap,max_fits)
    if max_trials*len(plan)>max_fits: raise ValueError('Distributed trial budget exceeds max_fits')
    scorers=_scorers(estimator,scoring,targets)
    objectives={name:"max" for name in scorers} if directions is None else dict(directions)
    if set(objectives)!=set(scorers) or any(value not in {"max","min"} for value in objectives.values()):
        raise ValueError("directions must map every scorer name to 'max' or 'min'")
    fingerprint=_distributed_fingerprint(estimator,features,targets,plan,groups,sample_weight,scorers)
    result=DistributedSearch(storage,space=space,max_trials=max_trials,fingerprint=fingerprint,seed=seed,
                             method=method,metrics=list(scorers),directions=objectives)
    result.cv_plan,result.scoring=plan,scorers
    return result


def _distributed_fingerprint(estimator,features,targets,plan,groups,sample_weight,scorers):
    from nil import __version__
    import platform
    return require('joblib','classical').hash(('nil-distributed-v1',platform.python_version(),require('joblib','classical').__version__,__version__,estimator,features,targets,plan,groups,sample_weight,
        scorers,require('sklearn','classical').__version__,require('numpy','classical').__version__))
