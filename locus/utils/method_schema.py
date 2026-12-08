from __future__ import annotations

SELECTION_MODES = {
    "locus": ("all", "topk", "randomk", "mu_plus_2sigma"),
    "izawa": ("mu_plus_2sigma_single_layer",),
    "iti": ("topk",),
}
SELECTION_KEYS = {
    "locus": ("mode", "k", "sigma_multiplier", "seed"),
    "izawa": ("mode", "sigma_multiplier", "layer", "min_heads"),
    "iti": ("mode", "k"),
}
METHOD_KEYS = {
    "locus": ("name", "scores_path", "selection", "strength", "subspace_fit"),
    "izawa": ("name", "scores_path", "selection", "strength"),
    "iti": ("name", "scores_path", "selection", "strength"),
}


def method_name(cfg) -> str:
    name = str(cfg.method.name)
    assert name in SELECTION_MODES, f"unknown method {name!r}: expected locus | izawa | iti"
    return name


def validate_method(cfg) -> None:
    """`cfg.method` has exactly the keys of its method and a selection mode it allows."""
    name = method_name(cfg)
    assert set(cfg.method.keys()) == set(METHOD_KEYS[name]), (
        f"method={name}: keys {sorted(cfg.method.keys())}, expected {sorted(METHOD_KEYS[name])}"
    )
    sel = cfg.method.selection
    assert set(sel.keys()) == set(SELECTION_KEYS[name]), (
        f"method={name}: selection keys {sorted(sel.keys())}, expected {sorted(SELECTION_KEYS[name])}"
    )
    assert str(sel.mode) in SELECTION_MODES[name], (
        f"method={name}: selection.mode={sel.mode!r} is not one of {SELECTION_MODES[name]}"
    )
    if name == "iti":
        assert type(sel.k) is int and sel.k > 0, (
            f"method=iti: set method.selection.k=<K> (the head budget), got {sel.k!r}"
        )


def sigma_rescale(cfg) -> bool:
    """ITI's update alpha * sigma * theta per head (Li et al. 2023, eq. 2)."""
    return method_name(cfg) == "iti"


def subspace_fit_enabled(cfg) -> bool:
    """LocUS's projection of the fit onto the SOMP subspace; izawa / iti never project."""
    if method_name(cfg) != "locus":
        return False
    return bool(cfg.method.subspace_fit.enabled)
