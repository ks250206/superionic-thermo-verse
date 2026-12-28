from contextlib import closing

from superionic_thermo_verse.cli import main
from superionic_thermo_verse.lab import Lab
from superionic_thermo_verse.store import Store


def test_elements(capsys):
    assert main(["elements"]) == 0
    assert "+2, +4" in capsys.readouterr().out


def test_equilibrium(capsys):
    assert main(["equilibrium", "Li10GeP2S12", "-t", "800"]) == 0
    out = capsys.readouterr().out
    assert "Li+1 Ge+4 P+5 S-2" in out
    assert "lgps:Li10GeP2S12" in out


def test_phases(capsys):
    assert main(["phases", "S-P-Li", "--stable", "-t", "800"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Li-P-S at 800 K")
    assert "li7p3s11" not in out


def test_errors_are_reported(capsys):
    assert main(["equilibrium", "Fe2S3"]) == 2
    assert "unsupported element: Fe" in capsys.readouterr().err
    assert main(["equilibrium", "Li2S", "-t", "-5"]) == 2


def test_run_new_does_not_print_a_random_seed(capsys, tmp_path):
    db = str(tmp_path / "r.sqlite")
    assert main(["run", "new", "--world", "counterfactual", "--budget", "3", "--db", db]) == 0
    run_id = capsys.readouterr().out.strip()
    with closing(Store(db)) as store:
        seed = store.run(run_id).config.world_seed
        Lab(store, run_id).synthesize("Li3PS4", 700, "first try")
    assert main(["run", "list", "--db", db]) == 0
    assert main(["run", "show", run_id, "--reasons", "--db", db]) == 0
    out = capsys.readouterr().out
    assert "1/3" in out and "first try" in out
    assert str(seed) not in out
    assert main(["run", "show", "nope", "--db", db]) == 2
