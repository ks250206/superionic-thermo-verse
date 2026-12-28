import sqlite3

from superionic_thermo_verse.store import RunConfig, Store


def test_records_from_before_the_method_column_still_open(tmp_path):
    path = tmp_path / "runs.sqlite"
    store = Store(path)
    run = store.create_run(RunConfig("anchored", 0, 3))
    args = dict(formula="Li2S", composition="Li2S", temperature=500.0, reason="", observed={})
    store.add(run, status="ok", **args)
    store.close()
    with sqlite3.connect(path) as db:
        db.execute("ALTER TABLE proposals DROP COLUMN method")
    again = Store(path)
    assert [p.method for p in again.proposals(run.id)] == ["solid_state"]
    again.add(run, status="ok", **args, method="milling")
    assert [p.method for p in again.proposals(run.id)] == ["solid_state", "milling"]
    again.close()
