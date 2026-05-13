"""API tests for POST /synthesize and GET /synthesize/{task_id} endpoints."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

_GDB1 = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_GDB1))
sys.path.insert(0, str(_GDB1 / "pyhorn_api"))

from fastapi.testclient import TestClient
from pyhorn_api.app import app


@pytest.fixture
def client():
    return TestClient(app)


# ── Helpers to make async POST /synthesize run its background task immediately in tests ──

def _run_task_immediately(coro):
    """Mock for asyncio.create_task that runs the bg coroutine synchronously.

    In tests, asyncio.create_task schedules work on an event loop that
    TestClient manages.  This mock runs the coroutine to completion in the
    current thread so _synth_tasks is populated before the POST response
    is returned, allowing tests to GET the result immediately.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        # No running loop — create one and run the coroutine synchronously
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(coro)
        finally:
            loop.close()
        return coro
    else:
        # Inside an async context — defer to the running loop
        # Create a future that resolves when the coroutine completes
        async def _run_and_forget():
            await coro
        loop.create_task(_run_and_forget())
        return coro


@pytest.fixture
def valid_driver():
    return {
        "fs": 43.0,
        "qts": 0.269,
        "qes": 0.297,
        "qms": 2.81,
        "vas": 0.00222,
        "re": 7.8,
        "bl": 7.79,
        "mms": 0.0045,
        "cms": 0.0003,
        "rms": 0.28,
        "sd": 0.001327,
        "voltage": 2.83,
        "le": 0.0,
        "xmax": 0.0,
    }


def _mock_opt_result(**kwargs):
    """Return a mock OptimizationResult matching the solver's OptimizationResult shape."""
    defaults = dict(
        profile_type="exp",
        params={
            "throat_area": 0.001,
            "mouth_area": 0.02,
            "path_length": 1.0,
            "lrc": 0.05,
            "vtc": 0.0005,
        },
        cost=0.5,
        flatness_db=2.1,
        mean_spl=95.0,
        bass_deficit_db=3.0,
        excursion_ok=True,
        n_evaluations=500,
        horn=MagicMock(),
    )
    for k, v in kwargs.items():
        if k == "params":
            defaults[k].update(v)
        else:
            defaults[k] = v
    mock = MagicMock()
    for k, v in defaults.items():
        setattr(mock, k, v)
    return mock


class TestSynthesizeEndpoint:
    """Tests for POST /synthesize (async) + GET /synthesize/{task_id} (polling)."""

    def _do_synthesize(self, client, json_data, mock_results):
        """Perform async POST /synthesize and poll GET /synthesize/{task_id} in one call.

        Patches asyncio primitives so the background task runs to completion
        before the POST response is returned — letting tests check results synchronously.
        """
        with patch("pyhorn_api.routes.synthesize.optimize", return_value=mock_results), \
             patch("asyncio.create_task", _run_task_immediately):
            # POST returns {"task_id": ..., "status": "running"} immediately
            post_resp = client.post("/synthesize", json=json_data)
            assert post_resp.status_code == 200
            post_data = post_resp.json()
            assert "task_id" in post_data
            task_id = post_data["task_id"]

            # Poll once — with mocked asyncio primitives the task is already done
            poll_resp = client.get(f"/synthesize/{task_id}")
            assert poll_resp.status_code == 200
            return poll_resp.json()

    def test_valid_request_returns_200(self, client, valid_driver):
        """Valid synthesis request with mocked optimizer returns 200 via polling."""
        mock_results = [_mock_opt_result(rank=i+1) for i in range(3)]
        data = self._do_synthesize(client, {
            "driver": valid_driver,
            "fmin": 80.0,
            "fmax": 5000.0,
            "n_freq_points": 200,
            "top_n": 3,
            "enclosure_type": "BLH",
        }, mock_results)

        assert data["status"] == "done"
        assert "result" in data
        assert "results" in data["result"]
        assert len(data["result"]["results"]) == 3

    def test_custom_bounds_are_passed_to_config(self, client, valid_driver):
        """Explicit throat_area_min/max override defaults in OptimizationConfig."""
        with patch("pyhorn_api.routes.synthesize.optimize", return_value=[]) as mock_opt:
            resp = client.post("/synthesize", json={
                "driver": valid_driver,
                "fmin": 80.0,
                "fmax": 5000.0,
                "throat_area_min": 0.0005,
                "throat_area_max": 0.005,
                "path_length_min": 0.5,
                "path_length_max": 2.0,
                "enclosure_type": "BLH",
            })
            assert resp.status_code == 200
            cfg = mock_opt.call_args[0][1]  # positional: optimize(driver, config)
            assert cfg.throat_area_range == (0.0005, 0.005)
            assert cfg.path_length_range == (0.5, 2.0)

    def test_single_profile_type(self, client, valid_driver):
        """profile_types restricted to one value still returns results."""
        with patch("pyhorn_api.routes.synthesize.optimize", return_value=[_mock_opt_result()]):
            resp = client.post("/synthesize", json={
                "driver": valid_driver,
                "fmin": 80.0,
                "fmax": 5000.0,
                "profile_types": ["exp"],
                "enclosure_type": "BLH",
            })
        assert resp.status_code == 200

    def test_low_max_iter_is_accepted(self, client, valid_driver):
        """max_iter can be set to a low value (for fast testing)."""
        with patch("pyhorn_api.routes.synthesize.optimize", return_value=[]) as mock_opt:
            resp = client.post("/synthesize", json={
                "driver": valid_driver,
                "fmin": 80.0,
                "fmax": 5000.0,
                "max_iter": 5,
                "popsize": 5,
                "enclosure_type": "BLH",
            })
            assert resp.status_code == 200
            cfg = mock_opt.call_args[0][1]  # positional: optimize(driver, config)
            assert cfg.max_iter == 5

    def test_response_results_have_required_fields(self, client, valid_driver):
        """Each result item contains all expected SynthesizeResultItem fields."""
        mock_results = [_mock_opt_result()]
        data = self._do_synthesize(client, {
            "driver": valid_driver,
            "fmin": 80.0,
            "fmax": 5000.0,
            "enclosure_type": "BLH",
        }, mock_results)
        item = data["result"]["results"][0]
        for field in (
            "rank", "profile_type", "cost", "flatness_db",
            "mean_spl_db", "bass_deficit_db", "cutoff_frequency_hz",
            "excursion_ok", "n_evaluations",
            "throat_area_m2", "mouth_area_m2", "path_length_m",
        ):
            assert field in item, f"Missing field: {field}"

    def test_top_n_controls_result_count(self, client, valid_driver):
        """top_n is respected and echoed in the response."""
        mock_results = [_mock_opt_result() for _ in range(5)]
        data = self._do_synthesize(client, {
            "driver": valid_driver,
            "fmin": 80.0,
            "fmax": 5000.0,
            "top_n": 5,
            "enclosure_type": "BLH",
        }, mock_results)
        assert len(data["result"]["results"]) == 5

    # ── Error / validation cases ─────────────────────────────────────────────

    def test_missing_driver_returns_422(self, client):
        """Driver dict absent from request body → 422."""
        resp = client.post("/synthesize", json={
            "fmin": 80.0,
            "fmax": 5000.0,
            "enclosure_type": "BLH",
        })
        assert resp.status_code == 422

    def test_driver_missing_required_qts_returns_422(self, client, valid_driver):
        """Driver dict missing required Qts → 422."""
        del valid_driver["qts"]
        resp = client.post("/synthesize", json={
            "driver": valid_driver,
            "fmin": 80.0,
            "fmax": 5000.0,
            "enclosure_type": "BLH",
        })
        assert resp.status_code == 422

    def test_negative_fs_returns_422(self, client, valid_driver):
        """driver.fs < 0 → 422 (Pydantic gt=0 constraint on DriverSpecsIn.fs)."""
        driver = {**valid_driver, "fs": -10.0}
        resp = client.post("/synthesize", json={
            "driver": driver,
            "fmin": 80.0,
            "fmax": 5000.0,
            "enclosure_type": "BLH",
        })
        assert resp.status_code == 422

    def test_zero_qts_returns_422(self, client, valid_driver):
        """driver.qts = 0 → 422 (Pydantic gt=0 constraint on DriverSpecsIn.qts)."""
        driver = {**valid_driver, "qts": 0.0}
        resp = client.post("/synthesize", json={
            "driver": driver,
            "fmin": 80.0,
            "fmax": 5000.0,
            "enclosure_type": "BLH",
        })
        assert resp.status_code == 422

    def test_negative_sd_returns_422(self, client, valid_driver):
        """driver.sd < 0 → 422 (Pydantic gt=0 constraint on DriverSpecsIn.sd)."""
        driver = {**valid_driver, "sd": -0.001}
        resp = client.post("/synthesize", json={
            "driver": driver,
            "fmin": 80.0,
            "fmax": 5000.0,
            "enclosure_type": "BLH",
        })
        assert resp.status_code == 422

    def test_negative_fmin_returns_422(self, client, valid_driver):
        """fmin < 0 → 422."""
        resp = client.post("/synthesize", json={
            "driver": valid_driver,
            "fmin": -10.0,
            "fmax": 5000.0,
            "enclosure_type": "BLH",
        })
        assert resp.status_code == 422

    def test_fmin_greater_than_fmax_returns_422(self, client, valid_driver):
        """fmin >= fmax → 422."""
        resp = client.post("/synthesize", json={
            "driver": valid_driver,
            "fmin": 5000.0,
            "fmax": 80.0,
            "enclosure_type": "BLH",
        })
        assert resp.status_code == 422

    def test_negative_throat_area_min_returns_422(self, client, valid_driver):
        """throat_area_min < 0 → 422 (Pydantic gt=0 constraint)."""
        resp = client.post("/synthesize", json={
            "driver": valid_driver,
            "fmin": 80.0,
            "fmax": 5000.0,
            "throat_area_min": -0.001,
            "enclosure_type": "BLH",
        })
        assert resp.status_code == 422

    def test_invalid_enclosure_type_returns_422(self, client, valid_driver):
        """enclosure_type not in Literal['FLH', 'BLH'] → 422."""
        resp = client.post("/synthesize", json={
            "driver": valid_driver,
            "fmin": 80.0,
            "fmax": 5000.0,
            "enclosure_type": "BOGUS",
        })
        assert resp.status_code == 422

    def test_optimizer_raises_valueerror_stored_in_task(self, client, valid_driver):
        """optimize() raising ValueError → error stored in task, retrievable via GET."""
        from pyhorn_api.routes import synthesize as synth_route
        with patch.object(synth_route, "optimize", side_effect=ValueError("Expansion ratio must exceed 1")), \
             patch("asyncio.create_task", _run_task_immediately):
            resp = client.post("/synthesize", json={
                "driver": valid_driver,
                "fmin": 80.0,
                "fmax": 5000.0,
                "enclosure_type": "BLH",
            })
        assert resp.status_code == 200
        task_id = resp.json()["task_id"]
        poll_resp = client.get(f"/synthesize/{task_id}")
        assert poll_resp.status_code == 200
        assert poll_resp.json()["status"] == "done"
        assert "Expansion ratio" in poll_resp.json()["error"]

    def test_timeout_exceeded_stored_in_task(self, client, valid_driver):
        """Optimizer timeout → timeout error stored in task, retrievable via GET."""
        from pyhorn_api.routes import synthesize as synth_route
        from concurrent.futures import TimeoutError as FuturesTimeoutError
        with patch.object(
            synth_route,
            "_run_optimize_with_timeout",
            side_effect=FuturesTimeoutError(),
        ), patch("asyncio.create_task", _run_task_immediately):
            resp = client.post("/synthesize", json={
                "driver": valid_driver,
                "fmin": 80.0,
                "fmax": 5000.0,
                "enclosure_type": "BLH",
                "timeout": 0.001,
            })
        assert resp.status_code == 200
        task_id = resp.json()["task_id"]
        poll_resp = client.get(f"/synthesize/{task_id}")
        assert poll_resp.status_code == 200
        assert poll_resp.json()["status"] == "done"
        assert "timeout" in poll_resp.json()["error"].lower()

    def test_negative_timeout_returns_422(self, client, valid_driver):
        """timeout <= 0 → 422 (Pydantic gt=0 constraint)."""
        resp = client.post("/synthesize", json={
            "driver": valid_driver,
            "fmin": 80.0,
            "fmax": 5000.0,
            "enclosure_type": "BLH",
            "timeout": -5.0,
        })
        assert resp.status_code == 422

    def test_zero_timeout_returns_422(self, client, valid_driver):
        """timeout = 0 → 422 (Pydantic gt=0 constraint)."""
        resp = client.post("/synthesize", json={
            "driver": valid_driver,
            "fmin": 80.0,
            "fmax": 5000.0,
            "enclosure_type": "BLH",
            "timeout": 0.0,
        })
        assert resp.status_code == 422

    def test_flh_enclosure_type_accepted(self, client, valid_driver):
        """FLH enclosure type is valid and returns 200."""
        with patch("pyhorn_api.routes.synthesize.optimize", return_value=[]) as mock_opt:
            resp = client.post("/synthesize", json={
                "driver": valid_driver,
                "fmin": 80.0,
                "fmax": 5000.0,
                "enclosure_type": "FLH",
            })
        assert resp.status_code == 200
        cfg = mock_opt.call_args[0][1]
        assert cfg.enclosure_type == "FLH"

    def test_mouth_area_min_negative_returns_422(self, client, valid_driver):
        """mouth_area_min < 0 → 422."""
        resp = client.post("/synthesize", json={
            "driver": valid_driver,
            "fmin": 80.0,
            "fmax": 5000.0,
            "mouth_area_min": -0.001,
            "enclosure_type": "BLH",
        })
        assert resp.status_code == 422

    def test_path_length_min_negative_returns_422(self, client, valid_driver):
        """path_length_min < 0 → 422."""
        resp = client.post("/synthesize", json={
            "driver": valid_driver,
            "fmin": 80.0,
            "fmax": 5000.0,
            "path_length_min": -0.5,
            "enclosure_type": "BLH",
        })
        assert resp.status_code == 422

    def test_lrc_min_negative_returns_422(self, client, valid_driver):
        """lrc_min < 0 → 422."""
        resp = client.post("/synthesize", json={
            "driver": valid_driver,
            "fmin": 80.0,
            "fmax": 5000.0,
            "lrc_min": -0.05,
            "enclosure_type": "BLH",
        })
        assert resp.status_code == 422

    def test_vtc_min_negative_returns_422(self, client, valid_driver):
        """vtc_min < 0 → 422."""
        resp = client.post("/synthesize", json={
            "driver": valid_driver,
            "fmin": 80.0,
            "fmax": 5000.0,
            "vtc_min": -0.0001,
            "enclosure_type": "BLH",
        })
        assert resp.status_code == 422

    def test_fmax_zero_returns_422(self, client, valid_driver):
        """fmax = 0 → 422 (ge=0 constraint; also fmin >= fmax validator fires)."""
        resp = client.post("/synthesize", json={
            "driver": valid_driver,
            "fmin": 0.0,
            "fmax": 0.0,
            "enclosure_type": "BLH",
        })
        assert resp.status_code == 422

    def test_seed_passed_to_config(self, client, valid_driver):
        """seed parameter is forwarded into OptimizationConfig."""
        with patch("pyhorn_api.routes.synthesize.optimize", return_value=[]) as mock_opt:
            resp = client.post("/synthesize", json={
                "driver": valid_driver,
                "fmin": 80.0,
                "fmax": 5000.0,
                "seed": 42,
                "enclosure_type": "BLH",
            })
        assert resp.status_code == 200
        cfg = mock_opt.call_args[0][1]
        assert cfg.seed == 42

    def test_popsize_passed_to_config(self, client, valid_driver):
        """popsize parameter is forwarded into OptimizationConfig."""
        with patch("pyhorn_api.routes.synthesize.optimize", return_value=[]) as mock_opt:
            resp = client.post("/synthesize", json={
                "driver": valid_driver,
                "fmin": 80.0,
                "fmax": 5000.0,
                "popsize": 8,
                "enclosure_type": "BLH",
            })
        assert resp.status_code == 200
        cfg = mock_opt.call_args[0][1]
        assert cfg.popsize == 8

    def test_max_iter_passed_to_config(self, client, valid_driver):
        """max_iter parameter is forwarded into OptimizationConfig."""
        with patch("pyhorn_api.routes.synthesize.optimize", return_value=[]) as mock_opt:
            resp = client.post("/synthesize", json={
                "driver": valid_driver,
                "fmin": 80.0,
                "fmax": 5000.0,
                "max_iter": 50,
                "enclosure_type": "BLH",
            })
        assert resp.status_code == 200
        cfg = mock_opt.call_args[0][1]
        assert cfg.max_iter == 50

    def test_flatness_weight_passed_to_config(self, client, valid_driver):
        """flatness_weight is forwarded into OptimizationConfig."""
        with patch("pyhorn_api.routes.synthesize.optimize", return_value=[]) as mock_opt:
            resp = client.post("/synthesize", json={
                "driver": valid_driver,
                "fmin": 80.0,
                "fmax": 5000.0,
                "flatness_weight": 5.0,
                "enclosure_type": "BLH",
            })
        assert resp.status_code == 200
        cfg = mock_opt.call_args[0][1]
        assert cfg.flatness_weight == 5.0

    def test_profile_types_allows_multiple_values(self, client, valid_driver):
        """profile_types with multiple entries returns 200."""
        with patch("pyhorn_api.routes.synthesize.optimize", return_value=[]) as mock_opt:
            resp = client.post("/synthesize", json={
                "driver": valid_driver,
                "fmin": 80.0,
                "fmax": 5000.0,
                "profile_types": ["exp", "hyp", "con"],
                "enclosure_type": "BLH",
            })
        assert resp.status_code == 200
        cfg = mock_opt.call_args[0][1]
        assert cfg.profile_types == ["exp", "hyp", "con"]

    def test_result_contains_lrc_and_vtc_when_present(self, client, valid_driver):
        """SynthesizeResultItem includes lrc_m and vtc_m3 when optimizer returns them."""
        mock_result = _mock_opt_result(
            params={
                "throat_area": 0.001,
                "mouth_area": 0.02,
                "path_length": 1.0,
                "lrc": 0.12,
                "vtc": 0.0008,
            },
        )
        data = self._do_synthesize(client, {
            "driver": valid_driver,
            "fmin": 80.0,
            "fmax": 5000.0,
            "enclosure_type": "BLH",
        }, [mock_result])
        item = data["result"]["results"][0]
        assert item["lrc_m"] is not None
        assert item["vtc_m3"] is not None
        assert item["lrc_m"] == 0.12
        assert item["vtc_m3"] == 0.0008

    def test_response_contains_fmin_and_fmax(self, client, valid_driver):
        """SynthesizeResponse contains fmin_hz and fmax_hz matching the request."""
        data = self._do_synthesize(client, {
            "driver": valid_driver,
            "fmin": 100.0,
            "fmax": 8000.0,
            "enclosure_type": "BLH",
        }, [_mock_opt_result()])
        assert data["result"]["fmin_hz"] == 100.0
        assert data["result"]["fmax_hz"] == 8000.0

    def test_zero_fmin_is_accepted(self, client, valid_driver):
        """fmin = 0 (lower boundary) is valid when fmax > 0."""
        with patch("pyhorn_api.routes.synthesize.optimize", return_value=[]) as mock_opt:
            resp = client.post("/synthesize", json={
                "driver": valid_driver,
                "fmin": 0.0,
                "fmax": 5000.0,
                "enclosure_type": "BLH",
            })
        assert resp.status_code == 200
        cfg = mock_opt.call_args[0][1]
        assert cfg.fmin == 0.0

    def test_missing_optional_bounds_dont_override_defaults(self, client, valid_driver):
        """When bounds are not provided, defaults are used (not None)."""
        with patch("pyhorn_api.routes.synthesize.optimize", return_value=[]) as mock_opt:
            resp = client.post("/synthesize", json={
                "driver": valid_driver,
                "fmin": 80.0,
                "fmax": 5000.0,
                "enclosure_type": "BLH",
                # no throat_area_min/max, path_length_min/max, etc.
            })
        assert resp.status_code == 200
        cfg = mock_opt.call_args[0][1]
        # throat_area_range, path_length_range, etc. should have non-None defaults
        assert cfg.throat_area_range[0] is not None
        assert cfg.throat_area_range[1] is not None
        assert cfg.path_length_range[0] is not None
        assert cfg.path_length_range[1] is not None

    def test_zero_fmin_zero_fmax_returns_422(self, client, valid_driver):
        """Both fmin=0 and fmax=0 → 422 (fmin >= fmax)."""
        resp = client.post("/synthesize", json={
            "driver": valid_driver,
            "fmin": 0.0,
            "fmax": 0.0,
            "enclosure_type": "BLH",
        })
        assert resp.status_code == 422

    # ── GET /synthesize/{task_id} — polling endpoint ───────────────────────────

    def test_get_synthesize_task_id_returns_200_with_status(self, client, valid_driver):
        """GET /synthesize/{task_id} after POST returns 200 with status field."""
        mock_results = [_mock_opt_result()]
        with patch("pyhorn_api.routes.synthesize.optimize", return_value=mock_results), \
             patch("asyncio.create_task", _run_task_immediately):
            post_resp = client.post("/synthesize", json={
                "driver": valid_driver,
                "fmin": 80.0,
                "fmax": 5000.0,
                "enclosure_type": "BLH",
            })
        assert post_resp.status_code == 200
        task_id = post_resp.json()["task_id"]
        poll_resp = client.get(f"/synthesize/{task_id}")
        assert poll_resp.status_code == 200
        assert "status" in poll_resp.json()

    def test_get_synthesize_task_id_unknown_returns_404(self, client):
        """GET /synthesize/{task_id} with unknown task_id → 404."""
        resp = client.get("/synthesize/nonexistent_task_id")
        assert resp.status_code == 404
        assert "Task not found" in resp.json()["detail"]

    def test_get_synthesize_task_id_returns_result_when_complete(self, client, valid_driver):
        """GET /synthesize/{task_id} returns result when task is done."""
        mock_results = [_mock_opt_result(cost=0.42)]
        with patch("pyhorn_api.routes.synthesize.optimize", return_value=mock_results), \
             patch("asyncio.create_task", _run_task_immediately):
            post_resp = client.post("/synthesize", json={
                "driver": valid_driver,
                "fmin": 80.0,
                "fmax": 5000.0,
                "top_n": 1,
                "enclosure_type": "BLH",
            })
        assert post_resp.status_code == 200
        task_id = post_resp.json()["task_id"]

        poll_resp = client.get(f"/synthesize/{task_id}")
        assert poll_resp.status_code == 200
        poll_data = poll_resp.json()
        assert poll_data["status"] == "done"
        assert poll_data["result"] is not None
        assert poll_data["error"] is None
        assert poll_data["result"]["results"][0]["cost"] == 0.42
