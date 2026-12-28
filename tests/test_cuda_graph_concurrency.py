"""Tests for the process-wide CUDA-graph capture reader-writer lock (#185)."""

from __future__ import annotations

import subprocess
import sys
import threading
import time

import pytest
import torch

from aimnet.calculators._cuda_lock import _CaptureLock, cuda_capture, cuda_work


class TestCaptureLock:
    """Unit tests for the writer-preferring, thread-reentrant reader-writer lock."""

    def test_shared_readers_run_concurrently(self):
        lock = _CaptureLock()
        barrier = threading.Barrier(2, timeout=2.0)
        errors: list[BaseException] = []

        def worker():
            try:
                lock.acquire_shared()
                try:
                    barrier.wait()
                finally:
                    lock.release_shared()
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=worker)
        t2 = threading.Thread(target=worker)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert not errors

    def test_exclusive_waits_for_readers_and_blocks_new_readers(self):
        lock = _CaptureLock()
        reader_entered = threading.Event()
        release_reader = threading.Event()
        writer_entered = threading.Event()
        release_writer = threading.Event()
        second_reader_entered = threading.Event()

        def first_reader():
            lock.acquire_shared()
            reader_entered.set()
            release_reader.wait(timeout=5.0)
            lock.release_shared()

        def writer():
            lock.acquire_exclusive()
            writer_entered.set()
            release_writer.wait(timeout=5.0)
            lock.release_exclusive()

        def second_reader():
            lock.acquire_shared()
            second_reader_entered.set()
            lock.release_shared()

        t_r1 = threading.Thread(target=first_reader)
        t_r1.start()
        assert reader_entered.wait(timeout=2.0)

        t_w = threading.Thread(target=writer)
        t_w.start()
        # Writer must wait while first_reader holds shared.
        assert not writer_entered.wait(timeout=0.05)

        # A new reader arriving while a writer is waiting must block (writer preference).
        t_r2 = threading.Thread(target=second_reader)
        t_r2.start()
        assert not second_reader_entered.wait(timeout=0.05)

        # Releasing first_reader lets writer enter, while second_reader still waits.
        release_reader.set()
        assert writer_entered.wait(timeout=2.0)
        assert not second_reader_entered.wait(timeout=0.05)

        # Releasing writer lets second_reader proceed.
        release_writer.set()
        assert second_reader_entered.wait(timeout=2.0)

        t_r1.join(timeout=5.0)
        t_w.join(timeout=5.0)
        t_r2.join(timeout=5.0)

    def test_reentrant_shared_bypasses_waiting_writer(self):
        """A thread already holding shared must be able to reenter shared while a writer waits."""
        lock = _CaptureLock()
        writer_waiting = threading.Event()
        writer_entered = threading.Event()

        def writer():
            writer_waiting.set()
            lock.acquire_exclusive()
            writer_entered.set()
            lock.release_exclusive()

        lock.acquire_shared()
        try:
            t_w = threading.Thread(target=writer)
            t_w.start()
            assert writer_waiting.wait(timeout=2.0)
            # Give the writer thread a moment to enter wait() and increment _writers_waiting.
            deadline = time.monotonic() + 2.0
            while lock._writers_waiting == 0 and time.monotonic() < deadline:
                time.sleep(0.005)
            assert lock._writers_waiting == 1

            # Reentering shared on the same thread must not deadlock against the waiting writer.
            lock.acquire_shared()
            lock.release_shared()
            assert not writer_entered.is_set()
        finally:
            lock.release_shared()

        assert writer_entered.wait(timeout=2.0)
        t_w.join(timeout=5.0)

    def test_exclusive_reentrancy_and_downgrade_to_shared(self):
        lock = _CaptureLock()
        lock.acquire_exclusive()
        try:
            lock.acquire_exclusive()
            try:
                lock.acquire_shared()
                lock.release_shared()
            finally:
                lock.release_exclusive()
            # Still holding outer exclusive lock.
            assert lock._writer == threading.get_ident()
            assert lock._writer_depth == 1
        finally:
            lock.release_exclusive()
        assert lock._writer is None

    def test_upgrade_shared_to_exclusive_raises(self):
        lock = _CaptureLock()
        lock.acquire_shared()
        try:
            with pytest.raises(RuntimeError, match="Cannot acquire CUDA-graph capture lock"):
                lock.acquire_exclusive()
            # Lock remains consistent and reusable after the rejected upgrade.
            assert lock._readers == 1
            assert lock._writer is None
        finally:
            lock.release_shared()
        assert lock._readers == 0

        # Exclusive acquisition works once shared is released.
        lock.acquire_exclusive()
        lock.release_exclusive()

    def test_unmatched_release_raises(self):
        lock = _CaptureLock()
        with pytest.raises(RuntimeError, match="release_shared"):
            lock.release_shared()
        with pytest.raises(RuntimeError, match="release_exclusive"):
            lock.release_exclusive()

    def test_cpu_cuda_work_is_noop_during_capture(self):
        entered = threading.Event()
        release = threading.Event()
        cpu_done = threading.Event()

        def holder():
            with cuda_capture():
                entered.set()
                release.wait(timeout=5.0)

        t = threading.Thread(target=holder)
        t.start()
        assert entered.wait(timeout=2.0)
        try:
            for dev in ("cpu", torch.device("cpu"), None):
                with cuda_work(dev):
                    pass
            cpu_done.set()
        finally:
            release.set()
            t.join(timeout=5.0)
        assert cpu_done.is_set()

    def test_cuda_work_blocks_during_cuda_capture(self):
        entered = threading.Event()
        release = threading.Event()
        cuda_entered = threading.Event()

        def holder():
            with cuda_capture():
                entered.set()
                release.wait(timeout=5.0)

        def reader():
            with cuda_work("cuda:0"):
                cuda_entered.set()

        t_w = threading.Thread(target=holder)
        t_w.start()
        assert entered.wait(timeout=2.0)

        t_r = threading.Thread(target=reader)
        t_r.start()
        assert not cuda_entered.wait(timeout=0.05)

        release.set()
        assert cuda_entered.wait(timeout=2.0)
        t_w.join(timeout=5.0)
        t_r.join(timeout=5.0)

    def test_cuda_lock_does_not_import_cuda_graph_backend(self):
        code = (
            "import sys; "
            "from aimnet.calculators import AIMNet2Calculator; "
            "assert not any(m.startswith('aimnet.calculators.cuda_graph') for m in sys.modules)"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)  # noqa: S603
        assert proc.returncode == 0, proc.stderr


def _methane_batch(device: str = "cuda") -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    methane = torch.tensor([
        [0.0, 0.0, 0.0],
        [0.63, 0.63, 0.63],
        [-0.63, -0.63, 0.63],
        [-0.63, 0.63, -0.63],
        [0.63, -0.63, -0.63],
    ])
    cluster = torch.cat([methane + 4.0 * g for g in torch.cartesian_prod(*[torch.arange(2.0)] * 3)])  # 40 atoms
    return {
        "coord": (cluster.expand(3, -1, 3) + 0.02 * torch.randn(3, 40, 3, generator=gen)).to(device),
        "numbers": torch.tensor([6, 1, 1, 1, 1]).repeat(8).expand(3, -1).contiguous().to(device),
        "charge": torch.zeros(3, device=device),
    }


def _periodic_waters(device: str = "cuda") -> dict[str, torch.Tensor]:
    water = [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]
    return {
        "coord": torch.tensor(water * 4, device=device),
        "numbers": torch.tensor([8, 1, 1] * 4, device=device),
        "charge": torch.zeros(4, device=device),
        "mol_idx": torch.arange(4, device=device).repeat_interleave(3),
        "cell": (9.0 * torch.eye(3, device=device)).repeat(4, 1, 1),
    }


@pytest.mark.gpu
def test_capture_concurrent_with_regular_periodic_calculator():
    """Issue #185: capturing/replaying/clearing in one thread while a regular periodic calculator runs in another."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    from aimnet.calculators import AIMNet2Calculator

    batch = _methane_batch("cuda")
    periodic = _periodic_waters("cuda")

    graphed = AIMNet2Calculator("aimnet2", device="cuda", nb_threshold=1, cuda_graph=True)
    if graphed._cuda_graph is None:
        pytest.skip("CUDA graphs are not available in this environment")
    regular = AIMNet2Calculator("aimnet2", device="cuda", nb_threshold=200)

    ref_periodic = regular(dict(periodic), forces=True)
    ref_p_e = ref_periodic["energy"].detach().clone()
    ref_p_f = ref_periodic["forces"].detach().clone()

    ref_batch = AIMNet2Calculator("aimnet2", device="cuda", nb_threshold=1)(dict(batch), forces=True)
    ref_b_e = ref_batch["energy"].detach().clone()
    ref_b_f = ref_batch["forces"].detach().clone()

    stop = threading.Event()
    worker_results: list[tuple[torch.Tensor, torch.Tensor]] = []
    main_results: list[tuple[torch.Tensor, torch.Tensor]] = []
    errors: list[tuple[str, BaseException]] = []

    def regular_worker():
        while not stop.is_set():
            try:
                out = regular(dict(periodic), forces=True)
                # Keep comparisons until after join so no non-AIMNet CUDA sync runs during capture.
                worker_results.append((out["energy"].detach(), out["forces"].detach()))
            except BaseException as exc:
                errors.append(("worker", exc))
                break

    thread = threading.Thread(target=regular_worker)
    thread.start()
    rounds = 15
    try:
        for _ in range(rounds):
            graphed.clear_cuda_graphs()
            for _ in range(3):
                out = graphed(dict(batch), forces=True)
                main_results.append((out["energy"].detach(), out["forces"].detach()))
    except BaseException as exc:
        errors.append(("main", exc))
    finally:
        stop.set()
        thread.join(timeout=30.0)

    assert not errors, f"Unexpected errors: {errors}"
    assert graphed._cuda_graph.captures == rounds
    assert len(worker_results) > 0
    for e, f in worker_results:
        torch.testing.assert_close(e, ref_p_e, atol=1e-3, rtol=1e-4)
        torch.testing.assert_close(f, ref_p_f, atol=1e-2, rtol=1e-3)
    for e, f in main_results:
        torch.testing.assert_close(e, ref_b_e, atol=1e-3, rtol=1e-4)
        torch.testing.assert_close(f, ref_b_f, atol=1e-2, rtol=1e-3)


@pytest.mark.gpu
def test_two_graphed_calculators_concurrent_capture_and_replay():
    """Two cuda_graph=True calculators in separate threads capture, replay, and clear concurrently."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    from aimnet.calculators import AIMNet2Calculator

    sparse_batch = _methane_batch("cuda")
    dense_batch = {
        "coord": sparse_batch["coord"][:, :15, :].contiguous(),
        "numbers": sparse_batch["numbers"][:, :15].contiguous(),
        "charge": sparse_batch["charge"].clone(),
    }

    calc_a = AIMNet2Calculator("aimnet2", device="cuda", nb_threshold=1, cuda_graph=True)
    calc_b = AIMNet2Calculator("aimnet2", device="cuda", nb_threshold=120, cuda_graph=True)
    if calc_a._cuda_graph is None or calc_b._cuda_graph is None:
        pytest.skip("CUDA graphs are not available in this environment")

    ref_a = AIMNet2Calculator("aimnet2", device="cuda", nb_threshold=1)(dict(sparse_batch), forces=True)["energy"]
    ref_b = AIMNet2Calculator("aimnet2", device="cuda", nb_threshold=120)(dict(dense_batch), forces=True)["energy"]

    errors: list[tuple[str, BaseException]] = []
    out_a: list[torch.Tensor] = []
    out_b: list[torch.Tensor] = []
    rounds = 10

    def run_calc(name, calc, data, sink):
        try:
            for _ in range(rounds):
                calc.clear_cuda_graphs()
                for _ in range(3):
                    sink.append(calc(dict(data), forces=True)["energy"].detach())
        except BaseException as exc:
            errors.append((name, exc))

    t1 = threading.Thread(target=run_calc, args=("sparse", calc_a, sparse_batch, out_a))
    t2 = threading.Thread(target=run_calc, args=("dense", calc_b, dense_batch, out_b))
    t1.start()
    t2.start()
    t1.join(timeout=60.0)
    t2.join(timeout=60.0)

    assert not errors, f"Unexpected errors: {errors}"
    assert calc_a._cuda_graph.captures == rounds
    assert calc_b._cuda_graph.captures == rounds
    for e in out_a:
        torch.testing.assert_close(e, ref_a, atol=1e-3, rtol=1e-4)
    for e in out_b:
        torch.testing.assert_close(e, ref_b, atol=1e-3, rtol=1e-4)


@pytest.mark.gpu
def test_sparse_overflow_rebuild_concurrent_with_regular_calculator():
    """Sparse neighbor-capacity overflow rebuild releases shared lock cleanly and coordinates with other threads."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    from aimnet.calculators import AIMNet2Calculator

    # Build a 40-atom system: spread out for initial capture (small neighbor capacity), then compressed to overflow.
    water = torch.tensor([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    grid = torch.cartesian_prod(*[torch.arange(3.0)] * 3)[:20]
    spread = (grid[:, None] * 8.0 + water[None]).reshape(1, -1, 3).cuda()
    dense = (grid[:, None] * 2.6 + water[None]).reshape(1, -1, 3).cuda()
    numbers = torch.tensor([8, 1, 1] * 20, device="cuda").unsqueeze(0)
    charge = torch.zeros(1, device="cuda")

    periodic = _periodic_waters("cuda")
    graphed = AIMNet2Calculator("aimnet2", device="cuda", nb_threshold=1, cuda_graph=True)
    if graphed._cuda_graph is None:
        pytest.skip("CUDA graphs are not available in this environment")
    regular = AIMNet2Calculator("aimnet2", device="cuda", nb_threshold=200)

    ref_dense = AIMNet2Calculator("aimnet2", device="cuda", nb_threshold=1)(
        {"coord": dense, "numbers": numbers, "charge": charge}, forces=True
    )["energy"]
    ref_periodic = regular(dict(periodic), forces=True)["energy"]

    stop = threading.Event()
    errors: list[tuple[str, BaseException]] = []
    worker_e: list[torch.Tensor] = []
    dense_e: list[torch.Tensor] = []

    def worker():
        while not stop.is_set():
            try:
                worker_e.append(regular(dict(periodic), forces=True)["energy"].detach())
            except BaseException as exc:
                errors.append(("worker", exc))
                break

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        for _ in range(5):
            graphed.clear_cuda_graphs()
            # Two calls on spread geometry capture with a low neighbor capacity.
            graphed({"coord": spread, "numbers": numbers, "charge": charge}, forces=True)
            graphed({"coord": spread, "numbers": numbers, "charge": charge}, forces=True)
            # Compressed geometry overflows neighbor capacity and triggers a rebuild capture.
            out = graphed({"coord": dense, "numbers": numbers, "charge": charge}, forces=True)
            dense_e.append(out["energy"].detach())
    except BaseException as exc:
        errors.append(("main", exc))
    finally:
        stop.set()
        thread.join(timeout=30.0)

    assert not errors, f"Unexpected errors: {errors}"
    assert graphed._cuda_graph.captures >= 10  # 5 initial captures + 5 overflow rebuilds
    assert len(worker_e) > 0
    for e in dense_e:
        torch.testing.assert_close(e, ref_dense, atol=1e-3, rtol=1e-4)
    for e in worker_e:
        torch.testing.assert_close(e, ref_periodic, atol=1e-3, rtol=1e-4)


@pytest.mark.gpu
@pytest.mark.ase
def test_ase_calculator_concurrent_with_graphed_capture():
    """AIMNet2ASE (H2D tensor setup + D2H numpy readback) coordinates cleanly with concurrent graph captures."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    from ase.build import molecule

    from aimnet.calculators import AIMNet2ASE, AIMNet2Calculator

    batch = _methane_batch("cuda")
    graphed = AIMNet2Calculator("aimnet2", device="cuda", nb_threshold=1, cuda_graph=True)
    if graphed._cuda_graph is None:
        pytest.skip("CUDA graphs are not available in this environment")

    ase_atoms = molecule("H2O")
    ase_atoms.calc = AIMNet2ASE(AIMNet2Calculator("aimnet2", device="cuda"))
    ref_ase_e = ase_atoms.get_potential_energy()

    stop = threading.Event()
    errors: list[tuple[str, BaseException]] = []
    ase_energies: list[float] = []

    def ase_worker():
        while not stop.is_set():
            try:
                ase_atoms.calc.reset()
                ase_energies.append(float(ase_atoms.get_potential_energy()))
            except BaseException as exc:
                errors.append(("ase", exc))
                break

    thread = threading.Thread(target=ase_worker)
    thread.start()
    try:
        for _ in range(10):
            graphed.clear_cuda_graphs()
            for _ in range(3):
                graphed(dict(batch), forces=True)
    except BaseException as exc:
        errors.append(("main", exc))
    finally:
        stop.set()
        thread.join(timeout=30.0)

    assert not errors, f"Unexpected errors: {errors}"
    assert len(ase_energies) > 0
    for e in ase_energies:
        assert abs(e - ref_ase_e) < 1e-4


@pytest.mark.gpu
def test_two_gpus_concurrent_capture_and_regular_calculator():
    """Two threads on two different GPUs coordinate cleanly while one captures a CUDA graph."""
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("Requires at least two CUDA GPUs")

    from aimnet.calculators import AIMNet2Calculator

    batch_gpu0 = _methane_batch("cuda:0")
    periodic_gpu1 = _periodic_waters("cuda:1")

    graphed = AIMNet2Calculator("aimnet2", device="cuda:0", nb_threshold=1, cuda_graph=True)
    if graphed._cuda_graph is None:
        pytest.skip("CUDA graphs are not available in this environment")
    regular = AIMNet2Calculator("aimnet2", device="cuda:1", nb_threshold=200)

    ref_gpu1 = regular(dict(periodic_gpu1), forces=True)["energy"].detach().clone()
    ref_gpu0 = (
        AIMNet2Calculator("aimnet2", device="cuda:0", nb_threshold=1)(dict(batch_gpu0), forces=True)["energy"]
        .detach()
        .clone()
    )

    stop = threading.Event()
    errors: list[tuple[str, BaseException]] = []
    gpu1_e: list[torch.Tensor] = []
    gpu0_e: list[torch.Tensor] = []

    def worker():
        while not stop.is_set():
            try:
                gpu1_e.append(regular(dict(periodic_gpu1), forces=True)["energy"].detach())
            except BaseException as exc:
                errors.append(("gpu1", exc))
                break

    thread = threading.Thread(target=worker)
    thread.start()
    rounds = 10
    try:
        for _ in range(rounds):
            graphed.clear_cuda_graphs()
            for _ in range(3):
                gpu0_e.append(graphed(dict(batch_gpu0), forces=True)["energy"].detach())
    except BaseException as exc:
        errors.append(("gpu0", exc))
    finally:
        stop.set()
        thread.join(timeout=30.0)

    assert not errors, f"Unexpected errors: {errors}"
    assert graphed._cuda_graph.captures == rounds
    assert len(gpu1_e) > 0
    for e in gpu1_e:
        torch.testing.assert_close(e, ref_gpu1, atol=1e-3, rtol=1e-4)
    for e in gpu0_e:
        torch.testing.assert_close(e, ref_gpu0, atol=1e-3, rtol=1e-4)
