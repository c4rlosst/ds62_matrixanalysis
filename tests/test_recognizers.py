import numpy as np

from hu.features import FEATURE_KINDS, Scaler, extract
from hu.letters import LETTERS, LetterStyle, render
from hu.recognizers import ImprovedModel, SimpleModel


def test_simple_model_learns_then_identifies_and_rejects():
    m = SimpleModel(level=1.0)
    assert m.classify(np.array([0.0, 0.0])) is None          # nothing learned yet
    m.learn(np.array([0.0, 0.0]), "A")
    m.learn(np.array([5.0, 0.0]), "B")
    assert m.classify(np.array([0.4, 0.3])) == "A"
    assert m.classify(np.array([4.8, 0.1])) == "B"
    assert m.classify(np.array([2.5, 0.0])) is None          # farther than L from both


def test_eq66_moves_stored_point_toward_new_sample():
    m = SimpleModel(alpha=4.0)
    m.learn(np.array([2.0, 2.0]), "A")
    m.learn(np.array([6.0, 10.0]), "A")
    np.testing.assert_allclose(m.points[0], [(3 * 2 + 6) / 4, (3 * 2 + 10) / 4])


def test_improved_model_follows_eqs_67_and_68():
    samples = [np.array([0.0, 0.0]), np.array([2.0, 0.0]), np.array([1.0, 3.0])]
    m = ImprovedModel()
    radius, mean = 0.0, samples[0].copy()
    m.learn(samples[0], "A")
    for n, s in enumerate(samples[1:], start=1):
        mean = (n * mean + s) / (n + 1)
        radius = max(radius, np.linalg.norm(mean - s))
        m.learn(s, "A")
    np.testing.assert_allclose(m.mean[0], np.mean(samples, axis=0))
    np.testing.assert_allclose(m.radius[0], radius)
    assert m.count[0] == 3


def test_improved_model_prefers_smaller_d_over_n_and_can_fall_back():
    m = ImprovedModel(initial_radius=10.0)
    for _ in range(4):
        m.learn(np.array([0.0, 0.0]), "A")
    m.learn(np.array([1.0, 0.0]), "B")
    # equally far from both means; A has four samples so D_A = d/4 < D_B = d/1
    assert m.classify(np.array([0.5, 0.0])) == "A"
    strict, loose = ImprovedModel(), ImprovedModel(fallback=True)
    for model in (strict, loose):
        model.learn(np.array([0.0, 0.0]), "A")
    assert strict.classify(np.array([3.0, 0.0])) is None
    assert loose.classify(np.array([3.0, 0.0])) == "A"


def test_rendered_letters_use_the_paper_gray_levels():
    for ch in "AMW":
        g = render(ch)
        assert g.shape == (16, 16)
        assert set(np.unique(g)) <= {0, 2, 4, 6, 8}
        assert g.sum() > 0


def test_features_are_pose_independent_at_fine_resolution():
    style = LetterStyle()
    for kind in ("xy", "hu4"):
        a = extract(render("K", style, n=64), kind)
        b = extract(render("K", style, n=64, theta=1.1, size=0.8, shift=(0.5, -0.3)), kind)
        np.testing.assert_allclose(b, a, rtol=0.05)


def test_all_feature_kinds_give_finite_vectors():
    g = render("R")
    for kind in FEATURE_KINDS:
        assert np.all(np.isfinite(extract(g, kind)))
    z = Scaler(np.array([extract(render(ch), "hu6") for ch in LETTERS]))
    assert np.all(np.isfinite(z(extract(g, "hu6"))))
