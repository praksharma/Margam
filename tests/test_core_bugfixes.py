"""Regression tests for core geometry, export, checkpoint, and JAXPI2 bugfixes."""
from copy import deepcopy
from functools import partial
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
import torch

from margam.components.evaluation_data import PointData, align_reference, validate_points
from margam.components.export import export_csv
from margam.components.geometry import sample_fluid_box
from margam.components.losses import apply_problem_measures
from margam.components.network_config import network_options
from margam.components.output_export import export_data
from margam.components.outputs import OutputRequest, evaluate_outputs
from margam.components.paraview_export import export_spacetime_pvd, export_vti
from margam.components.point_export import export_supplied, export_vtu
from margam.components.problem import PINNProblem, PointConstraint
from margam.methods.dsgnar import DSGNARPINN
from margam.methods.gpinn import GradientEnhancedPINN
from margam.methods.inverse_burgers import InverseBurgersNetwork, InverseBurgersPINN
from margam.methods.rba import ResidualAttentionPINN
from margam.methods.scale import ScalePINN
from margam.research import (
    ArchConfig,
    Jaxpi2CropTrainer,
    Jaxpi2MultiStageCropTrainer,
    Jaxpi2Optimizer,
    Jaxpi2SphereTrainer,
    Jaxpi2TrainingConfig,
    OptimConfig,
    Trainer,
    create_arch,
)
from margam.research.jaxpi2 import CropBoundaryReference, CropSampler, Domain, SpatialPools, SphereField, SphereSampler
from margam.templates.examples import example_config
from margam.templates.poisson import PoissonConfig, build_pinn, sample_problem


class CoreBugfixRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_sample_fluid_box_structured_samplers_cover_full_domain_and_retry_tiny_grid(self):
        # Built-in sphere_heat_3d uses Hammersley (512 points); must not carve an empty ~20% slab
        cfg = example_config('sphere_heat_3d')
        pts, _ = sample_problem(cfg)
        arr = np.asarray(pts, dtype=np.float64)
        self.assertEqual(len(arr), 512)
        dist = np.linalg.norm(arr - np.array([0.5, 0.5, 0.5]), axis=1)
        self.assertTrue(np.all(dist > 0.2))
        xs = np.sort(arr[:, 0])
        max_x_gap = float(max(xs[0], 1.0 - xs[-1], np.max(np.diff(xs))))
        self.assertLess(max_x_gap, 0.05)

        # 2D cylinder grid must cover the full [0, 2.2] channel without dropping the outlet
        cyl = {'kind': 'cylinder', 'center': (0.2, 0.2), 'radius': 0.05}
        grid_pts = np.asarray(sample_fluid_box([0.0, 0.0], [2.2, 0.41], 1000, 'grid', 7, cyl), dtype=np.float64)
        self.assertLessEqual(len(grid_pts), 1000)
        self.assertGreater(float(grid_pts[:, 0].max()), 2.1)
        self.assertLess(float(grid_pts[:, 0].min()), 0.1)

        # Stratified 3D sphere sampling must populate all 8 octants
        sph = {'kind': 'sphere', 'center': (0.5, 0.5, 0.5), 'radius': 0.2}
        strat_pts = np.asarray(sample_fluid_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 512, 'stratified', 7, sph), dtype=np.float64)
        self.assertEqual(len(strat_pts), 512)
        octants = set(zip((strat_pts[:, 0] > 0.5).tolist(), (strat_pts[:, 1] > 0.5).tolist(), (strat_pts[:, 2] > 0.5).tolist()))
        self.assertEqual(len(octants), 8)

        # Tiny grid counts on centered sphere must retry finer grids instead of failing at side=1
        for budget in (1, 4):
            tiny = np.asarray(sample_fluid_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], budget, 'grid', 7, sph), dtype=np.float64)
            self.assertEqual(len(tiny), budget)
            self.assertTrue(np.all(np.linalg.norm(tiny - 0.5, axis=1) > 0.2))

    def test_export_csv_supports_4d_spacetime3d_and_parametric_and_3d_fallback(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 4D SpaceTime3D
            st3 = PoissonConfig(shape='SpaceTime3D', pde_expression='D(u,t) - laplace(u)')
            p_st3 = root / 'st3.csv'
            export_csv(p_st3, {'config': st3, 'points': [[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]], 'values': [0.5, 1.5]})
            with p_st3.open(newline='', encoding='utf-8') as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows[0], ['x', 'y', 'z', 't', 'u'])
            self.assertEqual(len(rows), 3)

            # 5D SpaceTime3D + parametric axis
            st3p = PoissonConfig(
                shape='SpaceTime3D',
                pde_expression='D(u,t) - mu*laplace(u)',
                parametric_axes=({'name': 'mu', 'min': 0.5, 'max': 2.0, 'default': 1.0},),
            )
            p_st3p = root / 'st3p.csv'
            export_data(
                p_st3p,
                {'config': st3p, 'points': [[0.0, 0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0]], 'values': [0.1, 0.9]},
                'export',
            )
            with p_st3p.open(newline='', encoding='utf-8') as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows[0], ['x', 'y', 'z', 't', 'mu', 'u'])

            # 3D payload without config uses x,y,z fallback
            p_3d = root / 'fallback3d.csv'
            export_csv(p_3d, {'points': [[0.0, 0.5, 1.0]], 'values': [2.0]})
            with p_3d.open(newline='', encoding='utf-8') as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows[0], ['x', 'y', 'z', 'u'])

    def test_parametric_spacetime_paraview_pvd_and_steady_vti_vtu_exports(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # SpaceTime1D + param (t in [0, 0.5], mu in [2.0, 5.0] to distinguish bounds clearly)
            c1 = PoissonConfig(
                shape='SpaceTime1D',
                x_min=0.0, x_max=1.0,
                y_min=0.0, y_max=0.5,
                points=16, boundary_points=4, layers=(6,), iterations=1, device='cpu',
                pde_expression='D(u,t) - mu*laplace(u)',
                parametric_axes=({'name': 'mu', 'min': 2.0, 'max': 5.0, 'default': 3.0},),
            )
            m1 = build_pinn(c1)
            out1 = evaluate_outputs(m1, c1, [OutputRequest('pv', 'paraview', resolution=3)])['pv']
            for label, fn in (
                ('dispatch', lambda p: export_data(p, out1, 'paraview')),
                ('direct', lambda p: export_spacetime_pvd(p, out1)),
            ):
                pvd = root / f'st1_{label}.pvd'
                fn(pvd)
                datasets = ET.parse(pvd).getroot().findall('.//DataSet')
                self.assertEqual([float(ds.attrib['timestep']) for ds in datasets], [0.0, 0.25, 0.5])
                vti = ET.parse(root / datasets[0].attrib['file']).getroot().find('ImageData')
                self.assertEqual(vti.attrib['WholeExtent'], '0 2 0 0 0 0')

            # SpaceTime3D + param
            c3 = PoissonConfig(
                shape='SpaceTime3D',
                t_min=0.0, t_max=0.4,
                points=16, boundary_points=4, sampling='random', layers=(6,), iterations=1, device='cpu',
                pde_expression='D(u,t) - mu*laplace(u)',
                parametric_axes=({'name': 'mu', 'min': 2.0, 'max': 5.0, 'default': 3.0},),
            )
            m3 = build_pinn(c3)
            out3 = evaluate_outputs(m3, c3, [OutputRequest('pv', 'paraview', resolution=2)])['pv']
            pvd3 = root / 'st3.pvd'
            export_data(pvd3, out3, 'paraview')
            datasets3 = ET.parse(pvd3).getroot().findall('.//DataSet')
            self.assertEqual([float(ds.attrib['timestep']) for ds in datasets3], [0.0, 0.4])
            vti3 = ET.parse(root / datasets3[0].attrib['file']).getroot().find('ImageData')
            self.assertEqual(vti3.attrib['WholeExtent'], '0 1 0 1 0 1')

            # Direct export_vti on steady parametric Rectangle and direct export_vtu on SphereObstacle3D + param
            crect = PoissonConfig(
                shape='Rectangle', points=16, boundary_points=4, layers=(6,), iterations=1, device='cpu',
                pde_expression='mu*laplace(u) + 1',
                parametric_axes=({'name': 'mu', 'min': 0.5, 'max': 2.0, 'default': 1.0},),
            )
            mrect = build_pinn(crect)
            out_rect = evaluate_outputs(mrect, crect, [OutputRequest('pv', 'paraview', resolution=3)])['pv']
            vti_direct = root / 'rect_param.vti'
            export_vti(vti_direct, out_rect)
            self.assertEqual(ET.parse(vti_direct).getroot().find('ImageData').attrib['WholeExtent'], '0 2 0 2 0 0')

            csph = PoissonConfig(
                shape='SphereObstacle3D', points=24, boundary_points=8, sampling='random', layers=(6,), iterations=1, device='cpu',
                pde_expression='mu*laplace(u)',
                parametric_axes=({'name': 'mu', 'min': 0.5, 'max': 2.0, 'default': 1.0},),
            )
            msph = build_pinn(csph)
            out_sph = evaluate_outputs(msph, csph, [OutputRequest('pv', 'paraview', resolution=3)])['pv']
            vtu_direct = root / 'sph_param.vtu'
            export_vtu(vtu_direct, out_sph)
            self.assertEqual(ET.parse(vtu_direct).getroot().attrib['type'], 'UnstructuredGrid')

    def test_parametric_spacetime_supplied_ids_reference_alignment_and_export(self):
        cfg = PoissonConfig(
            shape='SpaceTime1D',
            x_min=0.0, x_max=1.0,
            y_min=0.0, y_max=1.0,
            pde_expression='D(u,t) - mu*laplace(u)',
            parametric_axes=({'name': 'mu', 'min': 0.5, 'max': 2.0, 'default': 1.0},),
        )
        # Same point_id at distinct physical times (t=0.0 vs t=0.5) and fixed mu=1.0 must be accepted
        pts = [[0.2, 0.0, 1.0], [0.8, 0.0, 1.0], [0.2, 0.5, 1.0], [0.8, 0.5, 1.0]]
        ids = ['s1', 's2', 's1', 's2']
        validated = validate_points(pts, cfg, ids=ids)
        self.assertEqual(validated.shape, (4, 3))

        # Duplicate point_id within the SAME physical time frame (t=0.0) despite different mu must be rejected
        with self.assertRaisesRegex(ValueError, 'unique'):
            validate_points([[0.2, 0.0, 0.5], [0.2, 0.0, 1.5]], cfg, ids=['s1', 's1'])

        # align_reference with IDs must cluster by physical time t (not mu)
        ref = PointData(
            points=[pts[2], pts[0], pts[3], pts[1]],
            point_ids=[ids[2], ids[0], ids[3], ids[1]],
            values=[[30.0], [10.0], [40.0], [20.0]],
            provenance={'kind': 'supplied', 'source_name': 'ref.csv', 'sha256': '0' * 64},
        )
        aligned = align_reference(ref, pts, ids, cfg)
        np.testing.assert_allclose(aligned, [[10.0], [20.0], [30.0], [40.0]])

        # export_supplied groups PVD frames by t=0.0 and t=0.5 (not mu=1.0)
        with TemporaryDirectory() as tmp:
            pvd = Path(tmp) / 'supplied_param.pvd'
            export_supplied(
                pvd,
                {'config': cfg, 'points': pts, 'values': [1.0, 2.0, 3.0, 4.0], 'point_ids': ids, 'fields': ['u']},
            )
            datasets = ET.parse(pvd).getroot().findall('.//DataSet')
            self.assertEqual([float(ds.attrib['timestep']) for ds in datasets], [0.0, 0.5])

    def test_affine_fourier_accepts_3d_z_and_parametric_coordinates(self):
        self.assertEqual(network_options('affine_fourier', {'input_transform': 'x; y; z'})['input_transform'], 'x; y; z')
        c3d = PoissonConfig(shape='Box3D', network_type='affine_fourier', network_options={'input_transform': 'x; y; z; z-1'})
        c3d.validate()

        cparam = PoissonConfig(
            shape='Rectangle',
            pde_expression='mu*laplace(u) + 1',
            parametric_axes=({'name': 'mu', 'min': 0.5, 'max': 2.0, 'default': 1.0},),
            network_type='affine_fourier',
            network_options={'input_transform': 'x; y; mu-1'},
        )
        cparam.validate()

        with self.assertRaisesRegex(ValueError, 'Unknown affine coordinate'):
            PoissonConfig(shape='Interval', network_type='affine_fourier', network_options={'input_transform': 'z'}).validate()
        with self.assertRaisesRegex(ValueError, 'Unknown affine coordinate'):
            network_options('affine_fourier', {'input_transform': 'u + x'})

    def test_adaptive_sampling_corrupted_weights_and_2d_spacetime_measures(self):
        c = PoissonConfig(
            shape='Interval', points=8, pde_points='both', layers=(4,), device='cpu',
            adaptive_sampling={'method': 'importance', 'interval': 2, 'candidates': 16, 'chunk': 8, 'power': 2.0, 'mixture': 0.9},
        )
        m = build_pinn(c)
        m.train(3, display_every=0)
        for bad_w in ('corrupted', 123, torch.tensor(1.0)):
            st = deepcopy(m.training_state())
            st['sampling']['weights'] = bad_w
            with self.assertRaises(ValueError):
                m.load_training_state(st)

        # 2D+time boundary measures include * dt and cylinder perimeter
        st2 = PoissonConfig(shape='ChannelTime2D', x_min=0.0, x_max=2.0, y_min=0.0, y_max=1.0, t_min=0.0, t_max=3.0, cylinder_radius=0.1)
        prob = PINNProblem(
            lambda x, u: u,
            torch.zeros((2, 3)),
            [
                PointConstraint('left', torch.zeros((1, 3))),
                PointConstraint('bottom', torch.zeros((1, 3))),
                PointConstraint('cylinder', torch.zeros((1, 3))),
                PointConstraint('initial', torch.zeros((1, 3))),
            ],
        )
        apply_problem_measures(prob, st2)
        by_name = {cond.name: cond.measure for cond in prob.constraints}
        self.assertAlmostEqual(by_name['left'], 1.0 * 3.0)
        self.assertAlmostEqual(by_name['bottom'], 2.0 * 3.0)
        self.assertAlmostEqual(by_name['cylinder'], 2.0 * math.pi * 0.1 * 3.0)
        self.assertAlmostEqual(by_name['initial'], 2.0 * 1.0 - math.pi * 0.1 ** 2)

    def test_legacy_checkpoint_compat_and_uncompiled_or_malformed_guards(self):
        legacy_keys = ('z_min', 'z_max', 'sphere_x', 'sphere_y', 'sphere_z', 'sphere_radius', 'parametric_axes')

        def strip_legacy(cfg_dict):
            for k in legacy_keys:
                cfg_dict.pop(k, None)
            cfg_dict['fbpinn_settings'] = {'subdomains_x': 4}

        # 1) Expert single-window
        ce = example_config('expert_allen_cahn')
        ce.points = 16; ce.boundary_points = 4; ce.layers = (6,); ce.device = 'cpu'; ce.expert_settings['chunks'] = 2; ce.expert_settings['balance_every'] = 1
        me = build_pinn(ce); me.train(1, 0); ste = me.training_state()
        strip_legacy(ste['expert']['settings']['configuration'])
        ste['expert']['settings']['configuration']['dsgnar_settings'] = {'sketch_size': 32}
        build_pinn(ce).load_training_state(ste)

        # 2) TimeMarchingPINN (legacy config + malformed history raises ValueError)
        ct = deepcopy(ce); ct.expert_settings['windows'] = 2; ct.expert_settings['window_steps'] = 1
        mt = build_pinn(ct); mt.train(2, 0); stt = mt.training_state()
        strip_legacy(stt['marching']['configuration'])
        strip_legacy(stt['marching']['completed'][0]['expert']['settings']['configuration'])
        strip_legacy(stt['expert']['settings']['configuration'])
        build_pinn(ct).load_training_state(stt)
        for bad_hist in (None, [{}], [{}, {}], ['bad', 'bad']):
            bad = deepcopy(mt.training_state())
            bad['loss_history'] = bad_hist
            with self.assertRaises(ValueError):
                build_pinn(ct).load_training_state(bad)

        # 3) ScalePINN
        cs = PoissonConfig(shape='Interval', method='scale', sampling='random', points=8, boundary_points=2, layers=(4,), device='cpu')
        cs.scale_settings['fresh'] = False
        ms = build_pinn(cs); ms.train(1, 0); sts = ms.training_state()
        strip_legacy(sts['scale']['settings']['configuration'])
        build_pinn(cs).load_training_state(sts)

        # 4) gPINN
        cg = PoissonConfig(shape='Interval', method='gpinn', points=8, boundary_points=2, layers=(4,), device='cpu')
        mg = build_pinn(cg); mg.train(1, 0); stg = mg.training_state()
        strip_legacy(stg['gpinn']['configuration'])
        build_pinn(cg).load_training_state(stg)

        # 5) RBA
        cr = PoissonConfig(shape='Interval', method='rba', points=8, boundary_points=2, layers=(4,), device='cpu')
        mr = build_pinn(cr); mr.train(1, 0); strba = mr.training_state()
        strip_legacy(strba['rba']['settings']['configuration'])
        build_pinn(cr).load_training_state(strba)

        # 6) DSGNAR
        cd = PoissonConfig(shape='Interval', method='dsgnar', points=6, boundary_points=2, layers=(4,), device='cpu')
        cd.dsgnar_settings['sketch_size'] = 4
        md = build_pinn(cd); md.train(1, 0); std = md.training_state()
        strip_legacy(std['dsgnar']['configuration'])
        build_pinn(cd).load_training_state(std)

        # Uncompiled load_training_state raises RuntimeError (not AttributeError)
        prob = PINNProblem(lambda x, u: u, torch.linspace(0.1, 0.9, 4)[:, None], [PointConstraint('bc', torch.tensor([[0.0], [1.0]]))])
        net = torch.nn.Sequential(torch.nn.Linear(1, 4), torch.nn.Tanh(), torch.nn.Linear(4, 1))
        for uncompiled in (
            ScalePINN(prob, deepcopy(net), config=cs),
            GradientEnhancedPINN(prob, deepcopy(net), coordinates=('x',), gradient_weights=cg.gpinn_weights),
            ResidualAttentionPINN(prob, deepcopy(net), settings=cr.rba_settings),
            DSGNARPINN(prob, deepcopy(net), settings=cd.dsgnar_settings),
            InverseBurgersPINN(prob, InverseBurgersNetwork(deepcopy(net), {'lambda_1': 0.0, 'log_lambda_2': -6.0}), weights={'pde': 1.0, 'bc': 1.0}, initial={'lambda_1': 0.0, 'log_lambda_2': -6.0}),
        ):
            with self.assertRaises(RuntimeError):
                uncompiled.load_training_state({})

        # Malformed InverseBurgersPINN network payload raises ValueError
        inv = InverseBurgersPINN(
            prob,
            InverseBurgersNetwork(deepcopy(net), {'lambda_1': 0.0, 'log_lambda_2': -6.0}),
            weights={'pde': 1.0, 'bc': 1.0},
            initial={'lambda_1': 0.0, 'log_lambda_2': -6.0},
        ).compile(device='cpu')
        inv.train(1, 0)
        for bad_net in (None, {'lambda_1': torch.tensor(True), 'log_lambda_2': torch.tensor(-6.0)}):
            bad_inv = deepcopy(inv.training_state())
            bad_inv['network'] = bad_net
            with self.assertRaises(ValueError):
                inv.load_training_state(bad_inv)

    def _make_jaxpi2_crop_parts(self):
        domain = Domain()
        axes = [np.linspace(a, b, 4) for a, b in zip(domain.lower, domain.upper)]
        t, x, y, z = np.meshgrid(np.arange(3) * 0.5, *axes, indexing='ij')
        arr = np.stack((x + y, 1.0 + 0.1 * t, 0.1 * y, 0.1 * z), axis=1)
        ref = CropBoundaryReference(arr, axes, 0.5, 1.0)
        pools = SpatialPools.from_domain(domain, volume_count=24, boundary_count=12, seed=7)
        q = torch.tensor([[0.0, 1.0, 0.7, 0.6], [0.0, 2.0, -0.7, 0.8]], dtype=torch.float32)
        v = torch.tensor([[1.0, 0.1, 0.0, 0.0], [0.9, 0.0, 0.1, 0.0]], dtype=torch.float32)
        sampler = CropSampler(domain, q, v, reference=ref, residual_count=8, boundary_count=2, initial_count=2, spatial_pools=pools)
        acfg = ArchConfig(arch_name='Mlp', input_dim=4, out_dim=4, num_layers=1, hidden_dim=6, activation='swish')
        return sampler, acfg

    def test_jaxpi2_checkpoint_validation_rollback_multistage_identity_and_warmup_step0(self):
        sampler, acfg = self._make_jaxpi2_crop_parts()
        cfg = Jaxpi2TrainingConfig(
            reynolds=100.0,
            causal_enabled=True,
            chunks=2,
            balance_start=0,
            balance_every=1,
            pseudo_time_enabled=True,
            pseudo_time_strategy='dynamic',
            pts_start=0,
            pts_every=1,
            optim=OptimConfig(optimizer='soap', learning_rate=1e-3, warmup_steps=10, schedule_free=True, qr_dtype='float32'),
        )
        # Uncompiled load_training_state raises RuntimeError
        raw_trainer = Jaxpi2CropTrainer(SphereField(create_arch(acfg)), sampler, cfg)
        with self.assertRaises(RuntimeError):
            raw_trainer.load_training_state({})

        trainer = raw_trainer.compile(device='cpu')
        # Step-0 round-trip with warmup_steps > 0 must succeed cleanly
        s0 = trainer.training_state()
        trainer.load_training_state(s0)
        s0_again = trainer.training_state()
        trainer.load_training_state(s0_again)

        trainer.train(2, display_every=0)
        good = trainer.training_state()

        # Reject empty/missing weights, pts_weights, excess loss_history, malformed balance/pts histories, wiped optimizer, bad SOAP GG/Q
        bad_cases = []
        b = deepcopy(good); b['weights'] = {}; bad_cases.append(('empty_weights', b))
        b = deepcopy(good); b['pts_weights'] = {'u': 1.0}; bad_cases.append(('missing_pts_key', b))
        b = deepcopy(good); b['loss_history'].append(deepcopy(b['loss_history'][0])); b['training_history'].append(b['training_history'][0]); bad_cases.append(('excess_history', b))
        b = deepcopy(good); b['balance_history'] = ['corrupted']; bad_cases.append(('bad_balance_hist', b))
        b = deepcopy(good); b['pts_history'] = [{'after_update': 99, 'targets': {}, 'pts_weights': {}}]; bad_cases.append(('bad_pts_hist', b))
        b = deepcopy(good); b['optimizer']['state'] = {}; bad_cases.append(('empty_opt_state', b))
        pid = next(
            k for k, v in good['optimizer']['state'].items()
            if isinstance(v.get('exp_avg'), torch.Tensor) and v['exp_avg'].ndim == 2
        )
        p_shape = good['optimizer']['state'][pid]['exp_avg'].shape
        b = deepcopy(good); b['optimizer']['state'][pid]['GG'] = []; bad_cases.append(('empty_soap_gg', b))
        b = deepcopy(good); b['optimizer']['state'][pid]['Q'] = [torch.zeros((p_shape[0], p_shape[0]), dtype=torch.bool), torch.zeros((p_shape[1], p_shape[1]))]; bad_cases.append(('bool_soap_q', b))
        b = deepcopy(good); b['optimizer']['state'][pid]['Q'] = [torch.zeros((2, 2)), torch.zeros((2, 2))]; bad_cases.append(('wrong_shape_soap_q', b))
        for label, bad in bad_cases:
            with self.subTest(case=label), self.assertRaises(ValueError):
                trainer.load_training_state(bad)

        # Atomic rollback on mid-load error must restore ALL live state (when restoring distinct s0) and NOT poison _failed_update
        before_iter = trainer.iter
        before_weights = deepcopy(trainer.weights)
        before_net = deepcopy(trainer.network.state_dict())
        before_rng = trainer.sampler.generator.get_state().clone()
        with patch.object(trainer.optimizer, 'load_state_dict', side_effect=RuntimeError('boom')):
            with self.assertRaisesRegex(RuntimeError, 'boom'):
                trainer.load_training_state(s0)
        self.assertEqual(trainer.iter, before_iter)
        self.assertEqual(trainer.weights, before_weights)
        for k, v in before_net.items():
            self.assertTrue(torch.equal(trainer.network.state_dict()[k], v))
        self.assertTrue(torch.equal(trainer.sampler.generator.get_state(), before_rng))
        self.assertIsNone(trainer._failed_update)
        trainer.train(1, display_every=0)
        self.assertEqual(trainer.iter, before_iter + 1)

        # Multi-stage trainer identity must reject Stage-0 checkpoints and mismatched stage_eps / prev_solution
        prev_net = SphereField(create_arch(acfg))
        prev_net.load_state_dict(trainer.network.state_dict())
        ms_cfg = Jaxpi2TrainingConfig(reynolds=100.0, causal_enabled=False, optim=OptimConfig(optimizer='adam', warmup_steps=0, schedule_free=False))
        ms_a = Jaxpi2MultiStageCropTrainer(SphereField(create_arch(acfg)), prev_net, 1e-2, sampler, ms_cfg).compile(device='cpu')
        ms_a.train(1, display_every=0)
        ms_state = ms_a.training_state()

        # Different stage_eps rejected
        ms_b = Jaxpi2MultiStageCropTrainer(SphereField(create_arch(acfg)), deepcopy(prev_net), 1e-3, sampler, ms_cfg).compile(device='cpu')
        with self.assertRaises(ValueError):
            ms_b.load_training_state(ms_state)

        # Different prev_solution weights rejected
        prev_alt = deepcopy(prev_net)
        with torch.no_grad():
            next(prev_alt.parameters()).add_(1.0)
        ms_c = Jaxpi2MultiStageCropTrainer(SphereField(create_arch(acfg)), prev_alt, 1e-2, sampler, ms_cfg).compile(device='cpu')
        with self.assertRaises(ValueError):
            ms_c.load_training_state(ms_state)

        # Stage-0 CropTrainer checkpoint rejected by Stage-1 MultiStageCropTrainer
        crop_same_cfg = Jaxpi2CropTrainer(SphereField(create_arch(acfg)), sampler, ms_cfg).compile(device='cpu')
        crop_same_cfg.train(1, display_every=0)
        with self.assertRaises(ValueError):
            ms_a.load_training_state(crop_same_cfg.training_state())

        # research.Trainer rejects empty Adam state for steps > 0, but still allows SGD(momentum=0)
        prob = PINNProblem(lambda x, u: u, torch.linspace(0.1, 0.9, 4)[:, None], [PointConstraint('bc', torch.tensor([[0.0], [1.0]]))])
        net_adam = torch.nn.Sequential(torch.nn.Linear(1, 4), torch.nn.Tanh(), torch.nn.Linear(4, 1))
        tr_adam = Trainer(prob, net_adam, checkpoint_id='adam-check-v1').compile(lr=1e-3, device='cpu')
        tr_adam.train(1, 0)
        bad_adam = deepcopy(tr_adam.training_state())
        bad_adam['optimizer']['state'] = {}
        with self.assertRaises(ValueError):
            tr_adam.load_training_state(bad_adam)

        net_sgd = torch.nn.Sequential(torch.nn.Linear(1, 4), torch.nn.Tanh(), torch.nn.Linear(4, 1))
        tr_sgd = Trainer(prob, net_sgd, checkpoint_id='sgd-check-v1').compile(optimizer=torch.optim.SGD, lr=1e-3, device='cpu')
        tr_sgd.train(1, 0)
        sgd_state = tr_sgd.training_state()
        tr_sgd.load_training_state(sgd_state)

    def test_jaxpi2_soap_float32_with_float64_qr_and_clamped_spatial_pools(self):
        # SOAP with float32 parameters and qr_dtype='float64' must step cleanly past step 1
        torch.manual_seed(0)
        p = torch.nn.Parameter(torch.randn(4, 4, dtype=torch.float32))
        opt = Jaxpi2Optimizer(
            [p],
            config=OptimConfig(optimizer='soap', learning_rate=1e-2, warmup_steps=0, schedule_free=True, precondition_frequency=1, qr_dtype='float64'),
        )
        for _ in range(4):
            opt.zero_grad()
            (p.square().sum()).backward()
            opt.step()
        self.assertTrue(torch.isfinite(p).all().item())
        self.assertEqual(p.dtype, torch.float32)

        # Cropped domain must clamp wake and near-sphere pools strictly inside domain bounds
        dom = Domain(lower=(-2.0, -2.0, -2.0), upper=(4.0, 2.0, 2.0), radius=0.5, duration=1.0)
        samp = SphereSampler(dom, torch.zeros((4, 4)), torch.zeros((4, 4)), residual_count=32, boundary_count=8, initial_count=4)
        wake = samp.pools['wake']
        self.assertLessEqual(float(wake[:, 0].max()), 4.0)
        self.assertGreaterEqual(float(wake[:, 1].min()), -2.0)
        self.assertLessEqual(float(wake[:, 1].max()), 2.0)
        self.assertGreaterEqual(float(wake[:, 2].min()), -2.0)
        self.assertLessEqual(float(wake[:, 2].max()), 2.0)

        # near_outer_radius <= domain.radius must raise ValueError immediately (no infinite loop)
        with self.assertRaises(ValueError):
            SpatialPools.from_domain(Domain(lower=(-2.0, -2.0, -2.0), upper=(4.0, 2.0, 2.0), radius=0.8), near_outer_radius=0.6)


if __name__ == '__main__':
    unittest.main()
