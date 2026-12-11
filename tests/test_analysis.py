import pandas as pd

from dynachron.analysis import run_core_algorithm


def test_run_core_algorithm():
    df = pd.DataFrame(
        {
            "sample_id": ["S01", "S02", "S03"],
            "value": [1.5, 0.8, 2.1],
            "p_value": [0.01, 0.20, 0.04],
        }
    )
    res = run_core_algorithm(df, threshold=0.05)
    assert len(res) == 2
    assert list(res["sample_id"]) == ["S01", "S03"]
