import numpy as np

from hu.data import FIG2_M
from hu.letters import LETTERS, render
from hu.moments import central_moments, grid_to_points
from scripts.letter_walkthrough import read_grid, report, walkthrough


def test_hand_shortcut_matches_library_moments():
    for ch in "APSX":
        s = walkthrough(render(ch))
        mu = s["mu"]
        np.testing.assert_allclose([s["mu20"], s["mu02"], s["mu11"]],
                                   [mu[(2, 0)], mu[(0, 2)], mu[(1, 1)]], rtol=1e-9, atol=1e-6)


def test_paper_m_reproduces_table_i_scale():
    s = walkthrough(FIG2_M)
    assert abs(s["X"] - 5.7356) / 5.7356 < 0.01
    assert s["m00"] == 586


def test_grid_file_in_both_formats(tmp_path):
    dots = tmp_path / "dots.txt"
    nums = tmp_path / "nums.txt"
    dots.write_text("\n".join("".join(str(v) if v else "." for v in row) for row in FIG2_M))
    nums.write_text("\n".join(" ".join(str(v) for v in row) for row in FIG2_M))
    np.testing.assert_array_equal(read_grid(dots), FIG2_M)
    np.testing.assert_array_equal(read_grid(nums), FIG2_M)


def test_report_runs_for_every_letter():
    for ch in LETTERS:
        text = report(walkthrough(render(ch)), ch)
        assert "Step 8" in text and f"Table I for {ch}" in text
