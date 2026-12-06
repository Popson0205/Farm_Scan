"""
Analysis history and problem tracking for a farm.

  * An analysis is one "Analyze farm" run: the indices it used, the verdict (healthy / watch / problem) and the
    problem areas it found. Every run is kept as its own record. Nothing from an earlier run is overwritten, so a
    new analysis starts fresh and the earlier ones stay in the history.

  * A problem is a patch of ground followed across analyses. When a new analysis finds a patch that overlaps an
    open problem, the patch continues that problem; otherwise it opens a new one. Every analysis adds a reading for
    each open problem (the index means inside its outline), so progress can be seen even after the patch is no
    longer flagged.

  * A farm manager can record a solution (which starts a new baseline) and any number of visits. Progress is
    worked out from the satellite readings since the baseline: improving, unchanged, worsening, or resolved.
"""
import uuid
from datetime import date as date_cls

import numpy as np
from psycopg.types.json import Jsonb
from rasterio.features import geometry_mask
from rasterio.warp import transform_geom
from shapely.geometry import shape

import annotations as annotations_mod
import db
import monitoring as monitoring_mod

# Two patches are treated as the same problem when their outlines overlap by at least this share of their combined area.
MATCH_IOU = 0.1
# A change in the primary index of at least this much (on the 0-1 vegetation scale) counts as a real change.
CHANGE_THRESHOLD = 0.05


def _iou(a_geom: dict, b_geom: dict) -> float:
    a, b = shape(a_geom), shape(b_geom)
    if a.is_empty or b.is_empty:
        return 0.0
    union = a.union(b).area
    return a.intersection(b).area / union if union else 0.0


def sample_means(arrays: dict[str, np.ndarray], geom4326: dict, transform, crs) -> dict:
    """The mean of each index inside an outline (EPSG:4326). None for an index with no valid pixels there."""
    shape_hw = next(iter(arrays.values())).shape
    geom = transform_geom("EPSG:4326", crs, geom4326)
    mask = geometry_mask([geom], out_shape=shape_hw, transform=transform, invert=True)
    out = {}
    for name, arr in arrays.items():
        vals = arr[mask & ~np.isnan(arr)]
        out[name] = round(float(vals.mean()), 3) if vals.size else None
    return out


def _level(index_name: str, key: str):
    return monitoring_mod.STRESS_LEVELS.get(index_name, {}).get(key)


# --------------------------------------------------------------------------
# Running an analysis
# --------------------------------------------------------------------------

def run_analysis(*, boundary_id: str, arrays: dict[str, np.ndarray], transform, crs, obs_date: str, source: str,
                 scene_id: str = None, created_by: str = None, sensitivity: float = 1.5,
                 min_area_m2: float = 400.0, create_notes: bool = False) -> dict:
    """Screens the indices, saves the analysis, and updates the farm's problems. Returns the analysis."""
    result = monitoring_mod.analyze_farm(arrays, transform, crs, sensitivity=sensitivity, min_area_m2=min_area_m2)
    summary, areas = result["summary"], result["areas"]
    analysis_id = str(uuid.uuid4())

    with db.tx() as conn:
        open_rows = conn.execute(
            "SELECT id::text AS id, primary_index, state, geometry, baseline, solution_baseline FROM problems "
            "WHERE boundary_id = %s AND state <> 'closed' ORDER BY created_at", (boundary_id,)).fetchall()

        # 1) each flagged patch either continues the open problem it overlaps most, or opens a new problem
        matched: dict[str, dict] = {}
        for a in areas:
            best, best_iou = None, 0.0
            for p in open_rows:
                if p["id"] in matched:
                    continue
                iou = _iou(a["geometry"], p["geometry"])
                if iou > best_iou:
                    best, best_iou = p, iou
            if best is not None and best_iou >= MATCH_IOU:
                matched[best["id"]] = a
                a["problem_id"] = best["id"]
            else:
                a["problem_id"] = str(uuid.uuid4())

        conn.execute(
            "INSERT INTO analyses (id, boundary_id, obs_date, source, scene_id, indices, sensitivity, min_area_m2, verdict, "
            "summary, areas, created_by) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (analysis_id, boundary_id, obs_date, source, scene_id, list(arrays), sensitivity, min_area_m2,
             summary["verdict"], Jsonb(summary), Jsonb(areas), created_by))

        for a in areas:
            readings = {k: v["mean"] for k, v in a["indices"].items()}
            if a["problem_id"] in matched:          # continues an open problem
                conn.execute(
                    "UPDATE problems SET geometry = %s, centroid_lat = %s, centroid_lng = %s, area_ha = %s, priority = %s, "
                    "found_by = %s, updated_at = now() WHERE id = %s",
                    (Jsonb(a["geometry"]), a["centroid"]["lat"], a["centroid"]["lng"], a["area_ha"], a["priority"],
                     a["found_by"], a["problem_id"]))
            else:
                conn.execute(
                    "INSERT INTO problems (id, boundary_id, first_analysis_id, primary_index, priority, geometry, "
                    "centroid_lat, centroid_lng, area_ha, found_by, baseline) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    (a["problem_id"], boundary_id, analysis_id, a["primary_index"], a["priority"], Jsonb(a["geometry"]),
                     a["centroid"]["lat"], a["centroid"]["lng"], a["area_ha"], a["found_by"], a["mean_value"]))
            conn.execute(
                "INSERT INTO problem_readings (problem_id, analysis_id, obs_date, flagged, priority, indices) "
                "VALUES (%s,%s,%s,true,%s,%s)",
                (a["problem_id"], analysis_id, obs_date, a["priority"], Jsonb(readings)))

        # 2) open problems that were not flagged this time: record what the satellite now sees there
        for p in open_rows:
            if p["id"] in matched:
                continue
            means = sample_means(arrays, p["geometry"], transform, crs)
            conn.execute(
                "INSERT INTO problem_readings (problem_id, analysis_id, obs_date, flagged, priority, indices) "
                "VALUES (%s,%s,%s,false,NULL,%s)",
                (p["id"], analysis_id, obs_date, Jsonb(means)))

        if create_notes:
            notes = [{"lat": a["centroid"]["lat"], "lng": a["centroid"]["lng"],
                      "comment": monitoring_mod.scouting_note_text(a, a["primary_index"], obs_date)} for a in areas]
            annotations_mod.add_auto_scouting_notes(boundary_id, analysis_id, notes, conn=conn)

    return {"id": analysis_id, "obs_date": obs_date, "source": source, "scene_id": scene_id,
            "indices": list(arrays), "sensitivity": sensitivity, "min_area_m2": min_area_m2,
            "summary": summary, "areas": areas, "verdict": summary["verdict"]}


# --------------------------------------------------------------------------
# Reading history
# --------------------------------------------------------------------------

def list_analyses(boundary_id: str) -> list[dict]:
    with db.tx() as conn:
        return conn.execute(
            "SELECT id::text AS id, obs_date, source, scene_id, indices, verdict, sensitivity, min_area_m2, "
            "summary->>'verdict_message' AS verdict_message, summary->>'flagged_pct_of_field' AS flagged_pct_of_field, "
            "jsonb_array_length(areas) AS area_count, created_by, created_at::text AS created_at "
            "FROM analyses WHERE boundary_id = %s ORDER BY created_at DESC", (boundary_id,)).fetchall()


def get_analysis(analysis_id: str, boundary_id: str) -> dict | None:
    with db.tx() as conn:
        row = conn.execute(
            "SELECT id::text AS id, obs_date, source, scene_id, indices, verdict, sensitivity, min_area_m2, summary, areas, "
            "created_by, created_at::text AS created_at FROM analyses WHERE id = %s AND boundary_id = %s",
            (analysis_id, boundary_id)).fetchone()
    return row


def latest_analysis(boundary_id: str) -> dict | None:
    with db.tx() as conn:
        row = conn.execute(
            "SELECT id::text AS id, obs_date, source, indices, verdict, summary, areas, created_at::text AS created_at "
            "FROM analyses WHERE boundary_id = %s ORDER BY created_at DESC LIMIT 1", (boundary_id,)).fetchone()
    return row


# --------------------------------------------------------------------------
# Problems: progress and visits
# --------------------------------------------------------------------------

def _readings(problem_id: str) -> list[dict]:
    with db.tx() as conn:
        return conn.execute(
            "SELECT obs_date, flagged, priority, indices FROM problem_readings WHERE problem_id = %s "
            "ORDER BY obs_date, created_at", (problem_id,)).fetchall()


def _visits(problem_id: str) -> list[dict]:
    with db.tx() as conn:
        return conn.execute(
            "SELECT id::text AS id, visited_on, visited_by, note, solution, outcome, created_at::text AS created_at "
            "FROM problem_visits WHERE problem_id = %s ORDER BY visited_on, created_at", (problem_id,)).fetchall()


def progress(problem: dict, readings: list[dict]) -> dict:
    """Where a problem stands, from its readings of the primary index since the baseline it is judged against."""
    primary = problem["primary_index"]
    if problem["state"] == "closed":
        return {"progress": "closed", "message": "Closed.", "baseline": None, "latest": None, "change": None,
                "latest_date": None}
    series = [{"date": r["obs_date"], "value": r["indices"].get(primary), "flagged": r["flagged"]}
              for r in readings if r["indices"].get(primary) is not None]
    if not series:
        return {"progress": "no_data", "message": "No satellite reading for this place yet.", "baseline": None,
                "latest": None, "change": None, "latest_date": None, "series": []}

    base = problem["solution_baseline"] if problem["solution_baseline"] is not None else problem["baseline"]
    latest = series[-1]
    last_reading = next(r for r in reversed(readings) if r["indices"].get(primary) is not None)
    change = None if base is None else round(latest["value"] - base, 3)
    watch = _level(primary, "watch")
    if not last_reading["flagged"] and watch is not None and latest["value"] >= watch:
        status = "resolved"
        message = f"{primary.upper()} is back to {latest['value']:.2f} and no longer flagged."
    elif change is None:
        status = "no_data"
        message = "Not enough readings yet to judge."
    elif change >= CHANGE_THRESHOLD:
        status = "improving"
        message = f"{primary.upper()} up {change:+.2f} since {'the solution' if problem['solution_baseline'] is not None else 'first flagged'}."
    elif change <= -CHANGE_THRESHOLD:
        status = "worsening"
        message = f"{primary.upper()} down {change:+.2f} since {'the solution' if problem['solution_baseline'] is not None else 'first flagged'}."
    else:
        status = "unchanged"
        message = f"{primary.upper()} is about the same ({change:+.2f})."
    return {"progress": status, "message": message, "baseline": base, "latest": latest["value"],
            "change": change, "latest_date": latest["date"], "series": series}


def _problem_row(problem_id: str, boundary_id: str) -> dict | None:
    with db.tx() as conn:
        return conn.execute(
            "SELECT id::text AS id, boundary_id::text AS boundary_id, first_analysis_id::text AS first_analysis_id, "
            "primary_index, state, priority, geometry, centroid_lat, centroid_lng, area_ha, found_by, baseline, solution, "
            "solution_at::text AS solution_at, solution_by, solution_baseline, closed_at::text AS closed_at, "
            "created_at::text AS created_at FROM problems WHERE id = %s AND boundary_id = %s",
            (problem_id, boundary_id)).fetchone()


def _problem_view(p: dict) -> dict:
    readings = _readings(p["id"])
    return {**p, "progress": progress(p, readings), "readings": [
                {"obs_date": r["obs_date"], "flagged": r["flagged"], "priority": r["priority"], "indices": r["indices"]}
                for r in readings],
            "visits": _visits(p["id"])}


def list_problems(boundary_id: str, include_closed: bool = False) -> list[dict]:
    q = ("SELECT id::text AS id, boundary_id::text AS boundary_id, first_analysis_id::text AS first_analysis_id, "
         "primary_index, state, priority, geometry, centroid_lat, centroid_lng, area_ha, found_by, baseline, solution, "
         "solution_at::text AS solution_at, solution_by, solution_baseline, closed_at::text AS closed_at, "
         "created_at::text AS created_at FROM problems WHERE boundary_id = %s")
    if not include_closed:
        q += " AND state <> 'closed'"
    q += " ORDER BY CASE priority WHEN 'high' THEN 0 WHEN 'medium' THEN 1 ELSE 2 END, created_at"
    with db.tx() as conn:
        rows = conn.execute(q, (boundary_id,)).fetchall()
    return [_problem_view(p) for p in rows]


def get_problem(problem_id: str, boundary_id: str) -> dict | None:
    p = _problem_row(problem_id, boundary_id)
    return _problem_view(p) if p else None


def record_visit(problem_id: str, boundary_id: str, *, visited_by: str, visited_on: str | None = None,
                 note: str = "", solution: str = "", outcome: str = "") -> dict:
    """Records a visit. A solution starts a new baseline: progress is then judged from the readings after it."""
    p = _problem_row(problem_id, boundary_id)
    if not p:
        raise KeyError("problem")
    if p["state"] == "closed":
        raise ValueError("This problem is closed. Reopen it to record more visits.")
    on = visited_on or date_cls.today().isoformat()
    readings = _readings(problem_id)
    primary = p["primary_index"]
    latest_value = next((r["indices"].get(primary) for r in reversed(readings) if r["indices"].get(primary) is not None), None)
    with db.tx() as conn:
        conn.execute(
            "INSERT INTO problem_visits (id, problem_id, visited_on, visited_by, note, solution, outcome) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s)",
            (str(uuid.uuid4()), problem_id, on, visited_by, note or None, solution or None, outcome or None))
        if solution:
            conn.execute(
                "UPDATE problems SET solution = %s, solution_at = now(), solution_by = %s, solution_baseline = %s, "
                "state = 'treated', updated_at = now() WHERE id = %s",
                (solution, visited_by, latest_value, problem_id))
        else:
            conn.execute("UPDATE problems SET updated_at = now() WHERE id = %s", (problem_id,))
    return get_problem(problem_id, boundary_id)


def close_problem(problem_id: str, boundary_id: str) -> dict | None:
    with db.tx() as conn:
        conn.execute("UPDATE problems SET state = 'closed', closed_at = now(), updated_at = now() "
                     "WHERE id = %s AND boundary_id = %s", (problem_id, boundary_id))
    return get_problem(problem_id, boundary_id)
