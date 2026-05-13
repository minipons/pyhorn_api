"""POST /synthesize — synthesise optimal horn geometry from T/S parameters (async).
GET /synthesize/{task_id} — poll status/result of a synthesis task."""

import asyncio
import sys
import numpy as np
from concurrent.futures import TimeoutError as FuturesTimeoutError
from fastapi import APIRouter, HTTPException
from pyhorn_core.solver.models import C
from pyhorn_core.solver.optimizer import OptimizationConfig, optimize as _optimize_impl
from pyhorn_api.schemas import SynthesizeRequest, SynthesizeResultItem

router = APIRouter(tags=["synthesis"])

# ── In-memory task store for async polling ────────────────────────────────────
_synth_tasks: dict[str, dict] = {}
_task_counter = 0


def _run_optimize_with_timeout(driver, config, timeout_s):
    """Run optimize() in a thread and raise FuturesTimeoutError if it exceeds timeout_s."""
    import threading

    result = []
    error = []

    def target():
        try:
            # Call through the module namespace so existing patch targets work:
            # patch("pyhorn_api.routes.synthesize.optimize", ...) patches the module attr
            mod = sys.modules[__name__]
            result.append(mod.optimize(driver, config))
        except Exception as e:
            error.append(e)

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout=timeout_s)
    if t.is_alive():
        raise FuturesTimeoutError(f"Optimizer exceeded timeout of {timeout_s}s")
    if error:
        raise error[0]
    return result[0]


# Re-export so patch("pyhorn_api.routes.synthesize.optimize", ...) still works
optimize = _optimize_impl


@router.post("/synthesize")
async def synthesize(req: SynthesizeRequest):
    """Kick off horn synthesis (async). Returns a task_id immediately.
    Poll GET /synthesize/{task_id} for results.

    Returns ``{"task_id": "...", "status": "running"}`` immediately.
    The task result (or error) is available via GET /synthesize/{task_id}.
    """
    global _task_counter
    task_id = str(_task_counter)
    _task_counter += 1

    _synth_tasks[task_id] = {"status": "running", "result": None, "error": None}

    async def _run():
        def _optimize_sync():
            try:
                driver = req.driver.to_core()
                config = OptimizationConfig(
                    fmin=req.fmin,
                    fmax=req.fmax,
                    n_freq_points=req.n_freq_points,
                    flatness_weight=req.flatness_weight,
                    sensitivity_weight=req.sensitivity_weight,
                    bass_extension_weight=req.bass_extension_weight,
                    excursion_penalty_weight=req.excursion_penalty_weight,
                    throat_area_penalty_weight=req.throat_area_penalty_weight,
                    min_expansion_ratio=req.min_expansion_ratio,
                    enclosure_type=req.enclosure_type,
                    profile_types=req.profile_types,
                    max_iter=req.max_iter,
                    popsize=req.popsize,
                    seed=req.seed,
                    top_n=req.top_n,
                )

                # Override bounds if explicitly provided
                if req.throat_area_min is not None or req.throat_area_max is not None:
                    ta_min = req.throat_area_min if req.throat_area_min is not None else config.throat_area_range[0]
                    ta_max = req.throat_area_max if req.throat_area_max is not None else config.throat_area_range[1]
                    config.throat_area_range = (ta_min, ta_max)
                if req.mouth_area_min is not None or req.mouth_area_max is not None:
                    ma_min = req.mouth_area_min if req.mouth_area_min is not None else config.mouth_area_range[0]
                    ma_max = req.mouth_area_max if req.mouth_area_max is not None else config.mouth_area_range[1]
                    config.mouth_area_range = (ma_min, ma_max)
                if req.path_length_min is not None or req.path_length_max is not None:
                    pl_min = req.path_length_min if req.path_length_min is not None else config.path_length_range[0]
                    pl_max = req.path_length_max if req.path_length_max is not None else config.path_length_range[1]
                    config.path_length_range = (pl_min, pl_max)
                if req.lrc_min is not None or req.lrc_max is not None:
                    lrc_min = req.lrc_min if req.lrc_min is not None else config.lrc_range[0]
                    lrc_max = req.lrc_max if req.lrc_max is not None else config.lrc_range[1]
                    config.lrc_range = (lrc_min, lrc_max)
                if req.vtc_min is not None or req.vtc_max is not None:
                    vtc_min = req.vtc_min if req.vtc_min is not None else config.vtc_range[0]
                    vtc_max = req.vtc_max if req.vtc_max is not None else config.vtc_range[1]
                    config.vtc_range = (vtc_min, vtc_max)

                results = _run_optimize_with_timeout(driver, config, timeout_s=req.timeout or 30.0)

                items: list[SynthesizeResultItem] = []
                for rank, r in enumerate(results[: config.top_n], start=1):
                    ta = r.params["throat_area"]
                    ma = r.params["mouth_area"]
                    pl = r.params["path_length"]
                    m_exp = np.log(ma / ta) / pl if pl > 0 else 0.0
                    fc_hz = (m_exp * C) / (4 * np.pi)
                    items.append(
                        SynthesizeResultItem(
                            rank=rank,
                            profile_type=r.profile_type,
                            cost=r.cost,
                            flatness_db=r.flatness_db,
                            mean_spl_db=r.mean_spl,
                            bass_deficit_db=r.bass_deficit_db,
                            cutoff_frequency_hz=fc_hz,
                            excursion_ok=r.excursion_ok,
                            n_evaluations=r.n_evaluations,
                            throat_area_m2=ta,
                            mouth_area_m2=ma,
                            path_length_m=pl,
                            lrc_m=r.params.get("lrc"),
                            vtc_m3=r.params.get("vtc"),
                        )
                    )
                _synth_tasks[task_id]["result"] = {
                    "fmin_hz": req.fmin,
                    "fmax_hz": req.fmax,
                    "results": [item.model_dump() for item in items],
                }
                _synth_tasks[task_id]["status"] = "done"
            except FuturesTimeoutError:
                _synth_tasks[task_id]["error"] = (
                    f"Optimizer exceeded timeout of {req.timeout}s. "
                    "Try reducing n_freq_points, max_iter, or increasing timeout."
                )
                _synth_tasks[task_id]["status"] = "done"
            except Exception as e:
                _synth_tasks[task_id]["error"] = str(e)
                _synth_tasks[task_id]["status"] = "done"

        await asyncio.to_thread(_optimize_sync)

    asyncio.create_task(_run())
    return {"task_id": task_id, "status": "running"}


@router.get("/synthesize/{task_id}")
async def get_synthesize_result(task_id: str):
    """Return the status/result of a synthesis task.

    Response shape:
      - 404: task unknown
      - 200: {"status": "running", "result": null, "error": null}
      - 200: {"status": "done", "result": {...}, "error": null}
      - 200: {"status": "done", "result": null, "error": "..."}
    """
    if task_id not in _synth_tasks:
        raise HTTPException(status_code=404, detail="Task not found")
    return _synth_tasks[task_id]
