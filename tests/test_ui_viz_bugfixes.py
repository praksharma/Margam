"""Regression tests for visualization layer, Solution Explorer lifecycle, and desktop UI contracts."""
from copy import deepcopy
import gc
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
import weakref

import numpy as np


def _sub_env(**extra):
    env = dict(
        os.environ,
        QT_QPA_PLATFORM="offscreen",
        CUDA_VISIBLE_DEVICES="",
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.update(extra)
    return env


class VisualizationAndUIBugfixTests(unittest.TestCase):
    def test_lazy_torch_import_across_viz_and_ui_modules(self):
        code = r"""
import sys
for mod in (
    'margam.visualization',
    'margam.ui.app',
    'margam.ui.solution_explorer',
    'margam.ui.viewport_2d',
    'margam.ui.viewport_3d',
    'margam.ui.output_views',
):
    __import__(mod)
    assert 'torch' not in sys.modules, f'torch eagerly imported by {mod}'
"""
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(__file__).resolve().parents[1],
            env=_sub_env(),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(res.returncode, 0, res.stdout + "\n" + res.stderr)

    def test_physical_time_frame_clustering_wide_and_micro_scales(self):
        from margam.visualization import from_arrays

        # Wide multi-scale range [0.0, 0.05, 1e8] must preserve 3 distinct frames
        pts_wide = np.array(
            [
                [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.05], [1.0, 0.0, 0.05], [0.0, 1.0, 0.05],
                [0.0, 0.0, 1e8], [1.0, 0.0, 1e8], [0.0, 1.0, 1e8],
            ],
            dtype=np.float64,
        )
        ds_wide = from_arrays(
            pts_wide,
            {"u": np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0])},
            coordinate_names=("x", "y", "t"),
        )
        self.assertEqual(ds_wide.num_frames, 3)
        np.testing.assert_allclose(ds_wide.times, [0.0, 0.05, 1e8], rtol=1e-12, atol=1e-12)
        self.assertEqual([len(f) for f in ds_wide._frame_indices], [3, 3, 3])

        # Many closely spaced early times plus a huge late timestamp must not chain-collapse
        ts = np.append(np.linspace(0.0, 1.0, 21), 1e9)
        pts_chain = np.column_stack([np.repeat([0.0, 1.0], len(ts)), np.tile(ts, 2)])
        ds_chain = from_arrays(pts_chain, {"u": np.zeros(len(pts_chain))}, coordinate_names=("x", "t"))
        self.assertEqual(ds_chain.num_frames, 22)

        # Micro-scale time range [0.0, 5e-13, 1e-12] must preserve all 3 frames
        pts_micro = np.array(
            [[0.0, 0.0], [1.0, 0.0], [0.0, 5e-13], [1.0, 5e-13], [0.0, 1e-12], [1.0, 1e-12]],
            dtype=np.float64,
        )
        ds_micro = from_arrays(pts_micro, {"u": np.arange(6, dtype=np.float64)}, coordinate_names=("x", "t"))
        self.assertEqual(ds_micro.num_frames, 3)
        np.testing.assert_allclose(ds_micro.times, [0.0, 5e-13, 1e-12], rtol=1e-12, atol=0.0)

        # Float64 arithmetic roundoff within one frame still merges cleanly
        pts_eps = np.array([[0.0, 0.3], [1.0, 0.1 + 0.2], [0.0, 0.6], [1.0, 0.6]], dtype=np.float64)
        ds_eps = from_arrays(pts_eps, {"u": np.arange(4, dtype=np.float64)}, coordinate_names=("x", "t"))
        self.assertEqual(ds_eps.num_frames, 2)

    def test_npz_loader_packed_matrices_and_nd_grid_vector_fields(self):
        from margam.visualization import from_file

        with TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 3 paired 2D points with packed (3, 3) values [u, v, p] must NOT expand to 9-pt grid
            p_packed_2d = root / "packed_3x3.npz"
            vals_3x3 = np.arange(9, dtype=np.float64).reshape(3, 3)
            np.savez(p_packed_2d, x=np.array([0.0, 0.3, 1.0]), y=np.array([0.1, 0.7, 0.2]), values=vals_3x3)
            ds_2d = from_file(p_packed_2d)
            self.assertEqual(ds_2d.points.shape, (3, 2))
            self.assertEqual(set(ds_2d.fields), {"u", "v", "p"})
            np.testing.assert_allclose(ds_2d.fields["u"], vals_3x3[:, 0])
            np.testing.assert_allclose(ds_2d.fields["p"], vals_3x3[:, 2])

            # 2 paired 3D points with packed (2, 4) values [u, v, w, p] must NOT expand to 8-pt grid
            p_packed_3d = root / "packed_2x4.npz"
            vals_2x4 = np.arange(8, dtype=np.float64).reshape(2, 4)
            np.savez(
                p_packed_3d,
                x=np.array([0.0, 1.0]),
                y=np.array([0.2, 0.8]),
                z=np.array([0.3, 0.7]),
                values=vals_2x4,
            )
            ds_3d = from_file(p_packed_3d)
            self.assertEqual(ds_3d.points.shape, (2, 3))
            self.assertEqual(set(ds_3d.fields), {"u", "v", "w", "p"})
            np.testing.assert_allclose(ds_3d.fields["w"], vals_2x4[:, 2])

            # 2D 3x3 regular grid with (3, 3, 3) packed vector values must expand and unpack u/v/p
            p_grid_vec = root / "grid_3x3_vec.npz"
            vec_333 = np.arange(27, dtype=np.float64).reshape(3, 3, 3)
            np.savez(
                p_grid_vec,
                x=np.array([0.0, 0.5, 1.0]),
                y=np.array([0.0, 0.5, 1.0]),
                values=vec_333,
            )
            ds_gv = from_file(p_grid_vec)
            self.assertEqual(ds_gv.points.shape, (9, 2))
            self.assertTrue(ds_gv.is_regular_grid(0))
            self.assertEqual(set(ds_gv.fields), {"u", "v", "p"})
            np.testing.assert_allclose(ds_gv.fields["u"], vec_333[..., 0].ravel())
            np.testing.assert_allclose(ds_gv.fields["v"], vec_333[..., 1].ravel())
            np.testing.assert_allclose(ds_gv.fields["p"], vec_333[..., 2].ravel())

    def test_csv_loader_whitespace_headers_and_utf8_bom(self):
        from margam.visualization import from_file

        with TemporaryDirectory() as tmp:
            root = Path(tmp)

            p_spaced = root / "spaced.csv"
            p_spaced.write_text(
                "point_id, x, y, u, ref u\np0, 0.0, 0.0, 1.0, 1.1\np1, 1.0, 1.0, 2.0, 2.2\n",
                encoding="utf-8",
            )
            ds_s = from_file(p_spaced)
            self.assertEqual(ds_s.coordinate_names, ("x", "y"))
            self.assertEqual(ds_s.points.shape, (2, 2))
            self.assertIn("u", ds_s.fields)
            self.assertTrue(ds_s.has_reference_for("u"))
            self.assertEqual(ds_s.point_ids, ["p0", "p1"])

            p_bom = root / "bom.csv"
            p_bom.write_text("\ufeffx,y,u\n0.0,0.0,3.0\n1.0,2.0,4.0\n", encoding="utf-8")
            ds_b = from_file(p_bom)
            self.assertEqual(ds_b.coordinate_names, ("x", "y"))
            self.assertEqual(set(ds_b.fields), {"u"})
            np.testing.assert_allclose(ds_b.points[:, 0], [0.0, 1.0])

    def test_scipy_free_3d_convex_hull_micro_2d_hull_exact_tiebreak_and_grid_detection(self):
        code = r"""
import sys
import numpy as np

class _BlockSciPy:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'scipy' or fullname.startswith('scipy.'):
            raise ImportError('Blocked scipy')
        return None

sys.meta_path.insert(0, _BlockSciPy())
for name in list(sys.modules):
    if name == 'scipy' or name.startswith('scipy.'):
        sys.modules.pop(name, None)

from margam.visualization.dataset import _detect_regular_grid, _scattered_interp

# 1. 3D tetrahedron: out-of-hull inside bbox must return NaN; interior must be finite
tet_pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
tet_vals = np.array([0.0, 1.0, 2.0, 3.0])
out_3d = _scattered_interp(tet_pts, tet_vals, np.array([[0.9, 0.9, 0.9], [0.1, 0.1, 0.1]]))
assert np.isnan(out_3d[0]), f'Expected NaN outside 3D hull, got {out_3d[0]}'
assert np.isfinite(out_3d[1]), f'Expected finite inside 3D hull, got {out_3d[1]}'

# Coplanar 3D cloud must return NaN (not bounding-box IDW extrapolation)
coplanar = np.array([[0.0, 0.0, 0.5], [1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [1.0, 1.0, 0.5]])
out_cop = _scattered_interp(coplanar, np.ones(4), np.array([[0.5, 0.5, 0.5]]))
assert np.isnan(out_cop[0])

# 2. Micro-scale 2D domain [0, 1e-6]^2: out-of-hull query (5e-6, 5e-6) must return NaN
pts_micro = np.array([[0.0, 0.0], [1e-6, 0.0], [0.0, 1e-6], [1e-6, 1e-6]])
vals_micro = np.array([1.0, 2.0, 3.0, 4.0])
out_micro = _scattered_interp(pts_micro, vals_micro, np.array([[5e-6, 5e-6], [5e-7, 5e-7]]))
assert np.isnan(out_micro[0]), f'Expected NaN outside micro 2D hull, got {out_micro[0]}'
assert np.isfinite(out_micro[1])

# 3. Exact-match tie-break picks true minimum distance even with unsorted argpartition
pts_dup = np.array([
    [0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0],
    [0.5 + 5e-13, 0.5], [0.5, 0.5], [0.2, 0.2], [0.8, 0.8], [0.3, 0.7],
])
vals_dup = np.array([0.0, 0.0, 0.0, 0.0, 999.0, 1.0, 0.0, 0.0, 0.0])
out_dup = _scattered_interp(pts_dup, vals_dup, np.array([[0.5, 0.5]]))
assert abs(float(out_dup[0]) - 1.0) < 1e-12, f'Expected exact value 1.0, got {out_dup[0]}'

# 4. Regular grid detection on micro-scale domain [0, 1e-6]^2 (11x11)
xs_m = np.linspace(0.0, 1e-6, 11)
ys_m = np.linspace(0.0, 1e-6, 11)
gx, gy = np.meshgrid(xs_m, ys_m, indexing='ij')
axes_m, _ = _detect_regular_grid(np.column_stack([gx.ravel(), gy.ravel()]))
assert axes_m is not None and len(axes_m[0]) == 11 and len(axes_m[1]) == 11
"""
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(__file__).resolve().parents[1],
            env=_sub_env(),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(res.returncode, 0, res.stdout + "\n" + res.stderr)

    def test_streamlines_2d_respects_nonuniform_axes(self):
        from margam.visualization.field_ops import compute_streamlines_2d

        xs = np.array([0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.19, 0.21, 0.6, 1.0])
        ys = np.linspace(0.0, 1.0, 10)
        gx, _ = np.meshgrid(xs, ys, indexing="xy")
        vx = np.where(gx < 0.2, 1.0, 0.0)
        vy = np.where(gx < 0.2, 0.0, 1.0)
        lines = compute_streamlines_2d(xs, ys, vx, vy, density=5, max_steps=40)
        self.assertGreater(len(lines), 0)
        checked = 0
        for line in lines:
            for a, b in zip(line[:-1], line[1:]):
                mx = 0.5 * (a[0] + b[0])
                if 0.25 <= mx <= 0.55:
                    checked += 1
                    self.assertGreater(abs(b[1] - a[1]), abs(b[0] - a[0]))
        self.assertGreater(checked, 0)

    def test_geometry_3d_subsampling_retains_upper_boundary_and_log_heightfield(self):
        from margam.visualization.geometry_3d import (
            build_heightfield_mesh,
            build_slice_mesh,
            marching_tetrahedra,
            normalize_bounds,
        )

        center, scale = normalize_bounds([(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)])
        xs50 = np.linspace(0.0, 1.0, 50)
        ys10 = np.linspace(0.0, 1.0, 10)
        zs10 = np.linspace(0.0, 1.0, 10)
        gx, _, _ = np.meshgrid(xs50, ys10, zs10, indexing="ij")
        mesh = marching_tetrahedra(xs50, ys10, zs10, gx, 0.99, center, scale, max_cells_per_axis=24)
        self.assertGreater(len(mesh["faces"]), 0)

        xs72 = np.linspace(0.0, 1.0, 72)
        ys72 = np.linspace(0.0, 1.0, 72)
        sm = build_slice_mesh(xs72, ys72, np.ones((72, 72)), "z", 0.5, center, scale, max_dim=36)
        self.assertAlmostEqual(float(sm["verts"][:, 0].max()), 1.0, places=6)
        self.assertAlmostEqual(float(sm["verts"][:, 1].max()), 1.0, places=6)

        xs88 = np.linspace(0.0, 1.0, 88)
        ys88 = np.linspace(0.0, 1.0, 88)
        neg_grid = -np.linspace(1.0, 100.0, 88 * 88).reshape(88, 88)
        hm = build_heightfield_mesh(xs88, ys88, neg_grid, warp_scale=0.5, log_scale=True, max_dim=44)
        self.assertAlmostEqual(float(hm["verts"][:, 0].max()), 1.0, places=6)
        self.assertLessEqual(float(np.max(np.abs(hm["verts"][:, 2]))), 0.5 + 1e-6)

    def test_mixed_3d_vorticity_and_with_difference_overflow_and_netcdf(self):
        from margam.visualization import DERIVED_VORTICITY_3D, from_arrays, from_file

        # Mixed regular frame 0 + unstructured frame 1 must not advertise DERIVED_VORTICITY_3D
        xs2 = np.linspace(0.0, 1.0, 2)
        gx, gy, gz = np.meshgrid(xs2, xs2, xs2, indexing="ij")
        f0 = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel(), np.zeros(8)])
        f1 = np.column_stack([gx.ravel()[:7], gy.ravel()[:7], gz.ravel()[:7], np.ones(7)])
        ds_mix = from_arrays(
            np.vstack([f0, f1]),
            {"u": np.ones(15), "v": np.ones(15), "w": np.ones(15)},
            coordinate_names=("x", "y", "z", "t"),
        )
        self.assertNotIn(DERIVED_VORTICITY_3D, ds_mix.available_fields())
        self.assertIn(DERIVED_VORTICITY_3D, ds_mix.available_fields(time_index=0))
        self.assertNotIn(DERIVED_VORTICITY_3D, ds_mix.available_fields(time_index=1))

        # Float64 subtraction overflow in with_difference must raise ValueError
        pts = np.array([[0.0, 0.0], [1.0, 1.0]])
        a = from_arrays(pts, {"u": np.array([1e308, 1.0])})
        b = from_arrays(pts, {"u": np.array([-1e308, 0.0])})
        with self.assertRaisesRegex(ValueError, "overflow"):
            a.with_difference(b)

        # NetCDF coord naming & dim transpose (optional xarray)
        try:
            import xarray as xr
        except ImportError:
            xr = None
        if xr is not None:
            with TemporaryDirectory() as tmp:
                nc_path = Path(tmp) / "dims.nc"
                u_xy = np.arange(6, dtype=np.float64).reshape(2, 3)
                v_yx = (u_xy * 10.0).T  # transposed dims (y, x)
                ds_xr = xr.Dataset(
                    data_vars={"u": (("x", "y"), u_xy), "v": (("y", "x"), v_yx), "z": (("other",), np.array([9.0]))},
                    coords={"x": ("x", np.array([0.0, 1.0])), "y": ("y", np.array([0.0, 0.5, 1.0]))},
                )
                ds_xr.to_netcdf(nc_path)
                loaded = from_file(nc_path)
                self.assertEqual(loaded.coordinate_names, ("x", "y"))
                np.testing.assert_allclose(loaded.fields["v"], loaded.fields["u"] * 10.0)

    def test_standalone_explore_deferred_close_and_repeated_block_calls(self):
        code = r"""
import threading
import time
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from margam.visualization import explore, from_arrays
import margam.ui.solution_explorer as se

pts = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
entered = threading.Event()
def slow_eval(sp, *, time_value=None, params=None):
    if threading.current_thread() is not threading.main_thread():
        entered.set()
        time.sleep(0.35)
    return {'u': np.full(len(sp), float((params or {}).get('mu', 1.0)))}

ds = from_arrays(
    pts, {'u': np.ones(4)}, coordinate_names=('x', 'y', 'mu'),
    live_evaluator=slow_eval,
    param_specs=[{'name': 'mu', 'min': 0.5, 'max': 2.0, 'default': 1.0}],
)

call_num = [0]
orig_show = se.SolutionExplorerWindow.show
def hooked_show(self):
    orig_show(self)
    call_num[0] += 1
    if call_num[0] == 1:
        def trigger_deferred():
            entered.clear()
            self.evaluate_live_params({'mu': 1.5}, sync=False)
            assert entered.wait(2.0), 'Worker did not enter slow_eval'
            assert self.is_evaluating()
            self.close()
            assert self._close_pending, 'Expected deferred close while worker is blocked'
        QTimer.singleShot(30, trigger_deferred)
    elif call_num[0] == 2:
        QTimer.singleShot(120, self.close)
se.SolutionExplorerWindow.show = hooked_show

# 1st call (owns_app=True): deferred close during slow worker must exit app.exec() cleanly
w1 = explore(ds, block=True)
assert not w1.isVisible() and not w1.is_evaluating()

# 2nd call (owns_app=False): block=True must still block until closed
t0 = time.monotonic()
w2 = explore(ds, block=True)
elapsed = time.monotonic() - t0
assert elapsed >= 0.08, f'Second explore(block=True) returned immediately after {elapsed:.3f}s'
assert not w2.isVisible()

app = QApplication.instance()
if app is not None:
    app.clipboard().clear()
    app.processEvents()
"""
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(__file__).resolve().parents[1],
            env=_sub_env(),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(res.returncode, 0, res.stdout + "\n" + res.stderr)
        self.assertNotIn("Destroyed while thread", res.stderr)

    def test_explorer_reopen_races_derived_response_viewports_and_window_leaks(self):
        code = r"""
import gc
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import numpy as np
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication
from shiboken6 import isValid

from margam.ui.app import Window
from margam.ui.solution_explorer import SolutionExplorerWindow
from margam.visualization import DERIVED_SPEED, from_arrays
from margam.visualization.colormaps import colormap_lut

app = QApplication([])
pts_p = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0]])

entered = threading.Event()
def slow_eval(sp, *, time_value=None, params=None):
    if threading.current_thread() is not threading.main_thread():
        entered.set()
        time.sleep(0.35)
    return {'u': np.full(len(sp), float((params or {}).get('mu', 1.0)))}

ds_p = from_arrays(
    pts_p, {'u': np.ones(4)}, coordinate_names=('x', 'y', 'mu'),
    live_evaluator=slow_eval,
    param_specs=[{'name': 'mu', 'min': 0.5, 'max': 2.0, 'default': 1.0}],
)

# 1. Reopen SolutionExplorerWindow during deferred close resets _close_pending
main = Window(state_directory=False)
main.show()
app.processEvents()
ex = main.show_solution_explorer(dataset=ds_p)
app.processEvents()
entered.clear()
ex.evaluate_live_params({'mu': 1.8}, sync=False)
assert entered.wait(2.0), 'Worker did not enter slow_eval before close'
ex.close()
app.processEvents()
assert not ex.isVisible() and ex._close_pending
ex2 = main.show_solution_explorer(dataset=ds_p)
app.processEvents()
assert ex2 is ex and not ex2._close_pending and ex2.isVisible()
ex2.evaluate_live_params({'mu': 1.6}, sync=True)
assert abs(float(ex2.dataset.fields['u'][0]) - 1.6) < 1e-6
deadline = time.monotonic() + 3.0
while ex2.is_evaluating() and time.monotonic() < deadline:
    app.processEvents()
    time.sleep(0.02)
app.processEvents()
assert ex2.isVisible(), 'Reopened SolutionExplorerWindow unexpectedly closed when old worker finished'
assert abs(float(ex2.dataset.fields['u'][0]) - 1.6) < 1e-6, 'Stale old worker result overwrote sync value'

# 2. Live parametric slider reset & set_study race conditions
entered.clear()
ex2.evaluate_live_params({'mu': 1.5}, sync=False)
assert entered.wait(2.0), 'Worker did not enter slow_eval before queueing pending'
ex2.evaluate_live_params({'mu': 1.9}, sync=False)
assert ex2._live_param_pending is not None
ex2.reset_continuous_params()
assert ex2._live_param_pending is None
deadline = time.monotonic() + 3.0
while ex2.is_evaluating() and time.monotonic() < deadline:
    app.processEvents()
    time.sleep(0.02)
time.sleep(0.05)
app.processEvents()
assert abs(float(ex2.dataset.fields['u'][0]) - 1.0) < 1e-6, 'Stale pending value overwrote reset'

class _MiniStudy:
    root = Path('mini-study')
    axes_meta = [{'index': 0, 'block': 'PDE', 'parameter': 'source', 'label': 'PDE · source', 'values': [10.0]}]
    completed_indices = [0]
    def trial_for_values(self, v): return 0
    def trial_choices(self, i): return [{'block': 'PDE', 'parameter': 'source', 'value': 10.0}]
    def trial_status(self, i): return 'completed'
    def output_ids_for_trial(self, i): return ['o1']
    def load_trial_dataset(self, i, output_id=None):
        return from_arrays(np.array([[0.0,0.0],[1.0,0.0],[0.0,1.0],[1.0,1.0]]), {'u': np.full(4, 42.0)}, title='Study DP0001')

ex2.set_dataset(ds_p)
entered.clear()
ex2.evaluate_live_params({'mu': 1.7}, sync=False)
assert entered.wait(2.0), 'Worker did not enter slow_eval before set_study'
ex2.set_study(_MiniStudy())
deadline = time.monotonic() + 3.0
while ex2.is_evaluating() and time.monotonic() < deadline:
    app.processEvents()
    time.sleep(0.02)
app.processEvents()
assert ex2.dataset.title == 'Study DP0001' and abs(float(ex2.dataset.fields['u'][0]) - 42.0) < 1e-6

# 3. Parent Window.closeEvent defers safely while child explorer worker is running
ex2.set_datasets({'main': ds_p})
entered.clear()
ex2.evaluate_live_params({'mu': 1.4}, sync=False)
assert entered.wait(2.0), 'Worker did not enter slow_eval before parent close'
main.undo_stack.setClean()
assert main.isVisible()
main.close()
app.processEvents()
assert main.isVisible(), 'Parent Window closed prematurely while explorer worker was still running'
deadline = time.monotonic() + 3.0
while (main.isVisible() or ex2.is_evaluating()) and time.monotonic() < deadline:
    app.processEvents()
    time.sleep(0.02)
app.processEvents()
assert not main.isVisible() and not ex2.is_evaluating()

# 4. plot_continuous_parametric_response computes derived fields (not raw u)
def vec_eval(sp, *, time_value=None, params=None):
    mu = float((params or {}).get('mu', 1.0))
    return {'u': np.zeros(len(sp)), 'v': np.full(len(sp), 3.0 * mu)}

ds_vec = from_arrays(
    pts_p, {'u': np.zeros(4), 'v': np.full(4, 3.0)}, coordinate_names=('x', 'y', 'mu'),
    live_evaluator=vec_eval,
    param_specs=[{'name': 'mu', 'min': 1.0, 'max': 3.0, 'default': 1.0}],
)
win_v = SolutionExplorerWindow(dataset=ds_vec)
win_v.field_combo.setCurrentText(DERIVED_SPEED)
_, ys_resp = win_v.plot_continuous_parametric_response(samples=5)
np.testing.assert_allclose(ys_resp, [3.0, 4.5, 6.0, 7.5, 9.0], atol=1e-6)
win_v.close()

# 5. Viewport2D points mode respects display_mode; 3D X-slice locate_max_error uses (y,z); Viewport3D log_scale works on negative fields
xs = np.linspace(0.0, 1.0, 5)
gx, gy = np.meshgrid(xs, xs, indexing='ij')
pts_2d = np.column_stack([gx.ravel(), gy.ravel()])
ds_err = from_arrays(pts_2d, {'u': np.full(25, 10.0)}, references={'u': np.zeros(25)})
win_2d = SolutionExplorerWindow(dataset=ds_err)
win_2d.repr_2d_combo.setCurrentIndex(win_2d.repr_2d_combo.findData('points'))
win_2d.display_mode_combo.setCurrentIndex(win_2d.display_mode_combo.findData('reference'))
app.processEvents()
lut = colormap_lut('viridis')
actual_rgb = tuple(int(c) for c in win_2d.viewport_2d._panels[0]['scatter_rgba'][0, :3])
assert actual_rgb == tuple(int(c) for c in lut[128]), f'Points mode ignored Reference display_mode: {actual_rgb}'
win_2d.close()

xs3 = np.linspace(0.0, 1.0, 4)
gx3, gy3, gz3 = np.meshgrid(xs3, xs3, xs3, indexing='ij')
pts_3d = np.column_stack([gx3.ravel(), gy3.ravel(), gz3.ravel()])
u3 = -(1.0 + pts_3d[:, 0] + pts_3d[:, 1] + pts_3d[:, 2])
ref3 = u3.copy()
target_i = int(np.argmin((pts_3d[:, 0] - 0.0) ** 2 + (pts_3d[:, 1] - 1.0) ** 2 + (pts_3d[:, 2] - xs3[2]) ** 2))
u3[target_i] -= 5.0
ds_3d = from_arrays(pts_3d, {'u': u3}, coordinate_names=('x', 'y', 'z'), references={'u': ref3})
win_3d = SolutionExplorerWindow(dataset=ds_3d)
win_3d.log_scale_check.setChecked(True)
win_3d.mode_3d_combo.setCurrentIndex(win_3d.mode_3d_combo.findData('cloud'))
app.processEvents()
assert win_3d.viewport_3d._cloud_pts is not None and len(win_3d.viewport_3d._cloud_pts) == len(pts_3d)
win_3d.mode_3d_combo.setCurrentIndex(win_3d.mode_3d_combo.findData('isosurface'))
app.processEvents()
assert sum(len(m['faces']) for m in win_3d.viewport_3d._meshes) > 0

win_3d.view_mode_combo.setCurrentIndex(win_3d.view_mode_combo.findData('2d'))
win_3d.slice_axis_combo.setCurrentIndex(win_3d.slice_axis_combo.findData('x'))
app.processEvents()
win_3d.locate_max_error()
hp = win_3d.viewport_2d.highlight_point
assert hp is not None and abs(hp[0] - 1.0) < 1e-6 and abs(hp[1] - float(xs3[2])) < 1e-6, f'Wrong X-slice highlight: {hp}'
win_3d.close()

# 6. Window clipboard observer disconnect & DesktopState undo_stack disconnect + monitor empty sides guard
with TemporaryDirectory() as td:
    w_leak = Window(state_directory=td)
    app.processEvents()
    mon = w_leak.add_node('Training Monitor')
    w_leak.config.shape = 'Prepared2D'
    w_leak.config.boundary_data = {'initial': {'path': 'dummy.csv', 'coordinates': 'x,y', 'normals': '', 'values': ''}}
    w_leak.monitor_records[mon.identifier] = [(1, {'total': 1.0, 'pde': 0.5, 'initial': 0.5})]
    w_leak.output_views.open(mon)
    w_leak.output_views.refresh(mon)  # must not raise ZeroDivisionError
    w_leak.undo_stack.setClean()
    w_leak.close()
    assert w_leak._clipboard_disconnected
    assert w_leak.desktop_state._disconnected
    w_leak.undo_stack.setClean()
    assert not w_leak.desktop_state.timer.isActive()
    w_leak.deleteLater()
    del mon
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()
    assert not isValid(w_leak), 'Expected Window C++ object to be deleted after deleteLater'
    QApplication.clipboard().setText('after-window-close')
    app.processEvents()
    w_leak.update_clipboard_actions()  # guarded by isValid(self)
    del w_leak
    gc.collect()

QApplication.clipboard().clear()
app.processEvents()
"""
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(__file__).resolve().parents[1],
            env=_sub_env(),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(res.returncode, 0, res.stdout + "\n" + res.stderr)
        self.assertNotIn("Traceback", res.stderr)

    def test_parametric_archive_cuda_fallback_float64_and_open_saved_run_live_scrub(self):
        code = r"""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import numpy as np
import torch
from PySide6.QtWidgets import QApplication

from margam.ui.app import Window
from margam.ui.model_document import decode_document
from margam.ui.run_document import load_run, save_run
from margam.visualization.loaders import _build_lazy_checkpoint_model, _build_live_evaluator, from_run_archive

torch.set_num_threads(1)
app = QApplication([])
w = Window(state_directory=False)
w.set_application_device('cpu')
try:
    assert w.load_example('parametric_poisson_2d')
    w.change('points', 32)
    w.change('boundary_points', 6)
    w.change('layers', (8,))
    w.change('iterations', 3)
    for node in w.scene.nodes():
        if node.kind in ('solution', 'comparison', 'export', 'paraview'):
            node.settings['resolution'] = 5
    assert w.start_training()
    deadline = time.monotonic() + 30.0
    while w.is_running() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert w.result is not None

    with TemporaryDirectory() as td:
        root = Path(td)
        run_path = root / 'param.margam-run.pt'
        assert w.save_current_run(run_path)

        # 1. Window.open_saved_run -> Solution Explorer exposes live_evaluator via loaded_checkpoint
        w2 = Window(state_directory=False)
        w2.set_application_device('cpu')
        assert w2.open_saved_run(run_path)
        ex = w2.show_solution_explorer()
        assert ex.dataset.live_evaluator is not None
        updated = ex.evaluate_live_params({'mu': 1.75}, sync=True)
        assert updated is not None and np.isfinite(updated.fields['u']).all()
        ex.close()
        w2.undo_stack.setClean()
        w2.close()

        # 2. CUDA-saved archive falls back to CPU when CUDA is unavailable
        run_data = load_run(run_path)
        cuda_data = deepcopy(run_data)
        cuda_data['model']['config']['device'] = 'cuda'
        cuda_path = root / 'cuda_param.margam-run.pt'
        save_run(cuda_path, cuda_data)
        orig_cuda = torch.cuda.is_available
        try:
            torch.cuda.is_available = lambda: False
            ds_cuda = next(iter(from_run_archive(cuda_path).values()))
            sp = ds_cuda.points[:, list(ds_cuda.spatial_indices)]
            out_cuda = ds_cuda.live_evaluator(sp, params={'mu': 1.5})
            assert np.isfinite(out_cuda['u']).all()
        finally:
            torch.cuda.is_available = orig_cuda

        # 3. float64 checkpoint weights evaluate cleanly under default float32 without leaking default dtype
        cfg_f64, _, _ = decode_document(run_data['model'])
        f64_ckpt = deepcopy(run_data['checkpoint'])
        for k, v in list(f64_ckpt['network'].items()):
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                f64_ckpt['network'][k] = v.double()
        assert torch.get_default_dtype() == torch.float32
        lazy_f64 = _build_lazy_checkpoint_model(cfg_f64, f64_ckpt)
        ev_f64 = _build_live_evaluator(lazy_f64, cfg_f64)
        out_f64 = ev_f64(sp, params={'mu': 1.5})
        assert lazy_f64.dtype == torch.float64
        assert torch.get_default_dtype() == torch.float32
        assert np.isfinite(out_f64['u']).all()
finally:
    app.clipboard().clear()
    w.undo_stack.setClean()
    w.close()
    app.processEvents()
"""
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(__file__).resolve().parents[1],
            env=_sub_env(),
            capture_output=True,
            text=True,
            timeout=90,
        )
        self.assertEqual(res.returncode, 0, res.stdout + "\n" + res.stderr)
        self.assertNotIn("Traceback", res.stderr)


if __name__ == "__main__":
    unittest.main()
