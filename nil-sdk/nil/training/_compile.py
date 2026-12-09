"""Opt-in PyTorch compilation without replacing model or checkpoint identities."""


def validate_compilation(backend, threads, regions=()):
    if backend not in (None, "inductor", "aot_eager"):
        raise ValueError("compile_backend must be None, 'inductor' or 'aot_eager'")
    if threads is not None and (backend != "inductor" or type(threads) is not int or threads < 1):
        raise ValueError("compile_threads requires Inductor and a positive integer")
    if not isinstance(regions, (list, tuple)) or any(
        not isinstance(path, str) or not path or any(not part for part in path.split("."))
        for path in regions
    ):
        raise ValueError("compile_regions must be a sequence of qualified submodule names")
    if regions and backend is None:
        raise ValueError("compile_regions requires compile_backend")
    for index, path in enumerate(regions):
        if any(path == other or path.startswith(other + ".") or other.startswith(path + ".")
               for other in regions[:index]):
            raise ValueError("Compilation regions must be unique and must not overlap")


def configure_compilation(model, backend, threads, regions=()):
    if backend is None:
        return
    try:
        targets = [model.get_submodule(path) for path in regions] if regions else [model]
    except AttributeError as exc:
        raise ValueError(f"Invalid compilation region: {exc}") from exc
    if len({id(target) for target in targets}) != len(targets):
        raise ValueError("Compilation regions must refer to distinct modules")
    options = {"options": {"compile_threads": threads}} if threads is not None else {}
    for target in targets:
        target.compile(backend=backend, **options)
