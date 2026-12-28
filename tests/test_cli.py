from superionic_thermo_verse.cli import main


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
