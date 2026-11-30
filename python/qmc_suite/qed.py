"""Exact-diagonalization references through QED_Spin (https://github.com/ze-bang/QED_Spin, import name `qed`; optional).

`to_builder(model)` exports a Model to qed.input.HamiltonianBuilder, so ED references are built from the same object
the QMC runs. Terms: zz, hz, hop, hx; loop terms raise. The model's constant is returned separately (the builder has
no identity term): E_model = E_qed + constant. `spectrum(model)` returns every eigenvalue, constant included."""


def _qed(qed):
    if qed is not None:
        return qed
    try:
        import qed as mod
    except ImportError as e:   # pragma: no cover - depends on the environment
        raise ImportError("qmc_suite.qed needs QED_Spin (import name `qed`): https://github.com/ze-bang/QED_Spin") from e
    return mod


def to_builder(model, qed=None):
    """(qed.input.HamiltonianBuilder, constant) for a Model with zz, hz, hop and hx terms."""
    qed = _qed(qed)
    Op = qed.input.Op
    b = qed.input.HamiltonianBuilder(model.n)
    for kind, sites, amps in model.terms:
        for s, a in zip(sites, amps):
            if kind == "zz":
                b.add_two_body(Op.Sz, s[0], Op.Sz, s[1], a)
            elif kind == "hz":
                b.add_one_body(Op.Sz, s[0], a)
            elif kind == "hop":
                b.add_two_body(Op.Sp, s[0], Op.Sm, s[1], -a)
                b.add_two_body(Op.Sm, s[0], Op.Sp, s[1], -a)
            elif kind == "hx":
                b.add_one_body(Op.Sp, s[0], -a)
                b.add_one_body(Op.Sm, s[0], -a)
            else:
                raise NotImplementedError(f"export of '{kind}' terms to QED_Spin is not implemented")
    return b, model.constant


def spectrum(model, qed=None, **kw):
    """Every eigenvalue of the model by QED_Spin (block-diagonal dense ED), constant included."""
    qed = _qed(qed)
    b, c = to_builder(model, qed)
    return qed.spectrum(b.to_operator(), **kw).energies + c
