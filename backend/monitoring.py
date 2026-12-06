"""
Field monitoring: turns index rasters into decisions an agronomist can act on.

  1. Observation history   - every processed image is saved (date, field stats,
                             data quality) so a field has a season timeline
                             instead of a single snapshot.
  2. Trend & alerts        - flags a field that is dropping vs its previous
                             observation or vs its own recent baseline.
  3. Problem areas         - finds contiguous patches that are stressed, using
                             the absolute thresholds below and each patch's
                             position within its own field. Every index that
                             supports a patch is recorded, so the report can say
                             which indices found it (NDVI alone is not the test).
                             A farm with no patches is reported as healthy.

Design notes
  * Absolute stress thresholds (STRESS_LEVELS) are sensible defaults for a
    growing crop. An agronomist should set them per crop and growth stage.
  * A pixel is a problem when it is below the stress threshold, or when it is
    below the watch level AND clearly lower than the rest of its field.
  * These are *screening* tools. A low patch means "stressed or different from
    the rest of the field" - the cause (nutrients, water, pests, stand gaps,
    soil) must be confirmed on the ground. Responses say what to check first.
  * Natural phenology (senescence, harvest) lowers vegetation indices too, so
    trend alerts are prompts to look, not diagnoses.
"""
from datetime import date as _date
from statistics import median

import numpy as np
from rasterio.crs import CRS
from rasterio.features import shapes as rio_shapes
from rasterio.transform import xy
from rasterio.warp import transform_geom
from scipy import ndimage as ndi
from shapely.geometry import shape, mapping

import db

# Indices where a LOW value means a crop problem (the direction we screen for).
LOW_IS_BAD = {"ndvi", "ndre", "ndmi", "savi", "evi"}

# Absolute thresholds per index. "stress": below this a pixel is stressed on its own.
# "watch": below this a pixel is flagged only when it is also clearly lower than the rest of the field.
# These are defaults for a growing crop. The agronomist should set them per crop and stage.
STRESS_LEVELS = {
    "ndvi": {"stress": 0.30, "watch": 0.45},
    "savi": {"stress": 0.25, "watch": 0.40},
    "evi": {"stress": 0.20, "watch": 0.35},
    "ndre": {"stress": 0.15, "watch": 0.25},
    "ndmi": {"stress": 0.00, "watch": 0.10},
}

# What to check first on the ground, per index.
CHECK_FIRST = {
    "ndvi": "Stand gaps / poor emergence, pests or disease, waterlogging, compaction.",
    "savi": "Stand gaps and thin canopy (soil-adjusted), poor emergence, early-season stress.",
    "evi": "Biomass shortfall in dense canopy: nutrient deficiency, disease, lodging.",
    "ndre": "Nitrogen / chlorophyll shortfall - take a leaf/tissue or SPAD reading.",
    "ndmi": "Crop water stress - check soil moisture, irrigation coverage, drainage, rooting.",
}

# Observations with less than this fraction of cloud-free field pixels are kept
# for the record but excluded from trend/alert logic (too unreliable).
MIN_VALID_FRACTION = 0.6

# Absolute change in the field mean that counts as a meaningful drop. Vegetation
# indices live on roughly a 0-1 scale, so 0.05 is a visible change in vigor.
DEFAULT_DROP_THRESHOLD = 0.05


# --------------------------------------------------------------------------
# Database
# --------------------------------------------------------------------------

def robust_stats(arr: np.ndarray) -> dict:
    """Mean/median/std/p10/p90 over valid (non-NaN) pixels."""
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return {"mean": None, "median": None, "std": None, "p10": None, "p90": None,
                "pixel_count": 0}
    return {
        "mean": float(np.mean(valid)), "median": float(np.median(valid)),
        "std": float(np.std(valid)),
        "p10": float(np.percentile(valid, 10)), "p90": float(np.percentile(valid, 90)),
        "pixel_count": int(valid.size),
    }


def save_observation(boundary_id: str, index_name: str, obs_date: str, source: str,
                     arr: np.ndarray, scene_id: str = None, cloud_cover: float = None,
                     valid_fraction: float = None) -> dict:
    """Persist one observation. Re-processing the same date/source replaces it."""
    st = robust_stats(arr)
    if valid_fraction is None:
        valid_fraction = 1.0
    with db.tx() as conn:
        conn.execute(
            "INSERT INTO observations (boundary_id, index_name, obs_date, source, scene_id, cloud_cover, valid_fraction, "
            "mean, median, std, p10, p90, pixel_count) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
            "ON CONFLICT (boundary_id, index_name, obs_date, source) DO UPDATE SET scene_id = EXCLUDED.scene_id, "
            "cloud_cover = EXCLUDED.cloud_cover, valid_fraction = EXCLUDED.valid_fraction, mean = EXCLUDED.mean, "
            "median = EXCLUDED.median, std = EXCLUDED.std, p10 = EXCLUDED.p10, p90 = EXCLUDED.p90, "
            "pixel_count = EXCLUDED.pixel_count, created_at = now()",
            (boundary_id, index_name, obs_date, source, scene_id, cloud_cover, valid_fraction,
             st["mean"], st["median"], st["std"], st["p10"], st["p90"], st["pixel_count"]))
    return {"obs_date": obs_date, "source": source, "valid_fraction": valid_fraction, **st}


def list_observations(boundary_id: str, index_name: str, source: str = None) -> list[dict]:
    q = ("SELECT id, boundary_id::text AS boundary_id, index_name, obs_date, source, scene_id, cloud_cover, valid_fraction, "
         "mean, median, std, p10, p90, pixel_count, created_at::text AS created_at FROM observations "
         "WHERE boundary_id = %s AND index_name = %s")
    params = [boundary_id, index_name]
    if source:
        q += " AND source = %s"
        params.append(source)
    q += " ORDER BY obs_date ASC"
    with db.tx() as conn:
        return conn.execute(q, params).fetchall()


# --------------------------------------------------------------------------
# Trend & alerts
# --------------------------------------------------------------------------

def analyze_trend(observations: list[dict], drop_threshold: float = DEFAULT_DROP_THRESHOLD) -> dict:
    """
    observations: rows from list_observations(), oldest first.

    Adds to each usable observation:
      change_vs_prev      mean minus the previous usable observation
      change_vs_baseline  mean minus the median of up to 4 earlier usable observations
    and raises an alert when either drop reaches `drop_threshold`.
    Observations below MIN_VALID_FRACTION are returned but marked usable=False.
    """
    series, alerts = [], []
    usable_means = []
    for o in observations:
        usable = (o["mean"] is not None and (o["valid_fraction"] or 0) >= MIN_VALID_FRACTION)
        item = {
            "obs_date": o["obs_date"], "source": o["source"], "mean": o["mean"],
            "p10": o["p10"], "p90": o["p90"], "valid_fraction": o["valid_fraction"],
            "cloud_cover": o["cloud_cover"], "usable": usable,
            "change_vs_prev": None, "change_vs_baseline": None,
        }
        if usable:
            if usable_means:
                item["change_vs_prev"] = o["mean"] - usable_means[-1]
                item["change_vs_baseline"] = o["mean"] - median(usable_means[-4:])
            usable_means.append(o["mean"])

            reasons = []
            if item["change_vs_prev"] is not None and item["change_vs_prev"] <= -drop_threshold:
                reasons.append(f"down {abs(item['change_vs_prev']):.2f} since the previous image")
            if (item["change_vs_baseline"] is not None
                    and item["change_vs_baseline"] <= -drop_threshold * 1.4):
                reasons.append(f"{abs(item['change_vs_baseline']):.2f} below the recent baseline")
            if reasons:
                item["alert"] = True
                alerts.append({"obs_date": o["obs_date"], "message": "; ".join(reasons)})
        series.append(item)

    usable_series = [s for s in series if s["usable"]]
    status = "insufficient_data"
    if len(usable_series) >= 2:
        d = usable_series[-1]["change_vs_prev"]
        status = "declining" if d <= -drop_threshold else "improving" if d >= drop_threshold else "stable"
    return {
        "series": series, "alerts": alerts, "status": status,
        "usable_count": len(usable_series),
        "excluded_count": len(series) - len(usable_series),
        "note": ("Alerts are prompts to inspect the field. Natural senescence or harvest also "
                 "lowers vegetation indices; confirm on the ground."),
    }


# --------------------------------------------------------------------------
# Raster helpers
# --------------------------------------------------------------------------

def _is_geographic(crs) -> bool:
    try:
        return CRS.from_user_input(crs).is_geographic
    except Exception:
        return False


def pixel_area_m2(transform, crs, shape_hw: tuple) -> float:
    """Ground area of one pixel in m^2 (handles metric CRS and degrees)."""
    if _is_geographic(crs):
        lat_mid = transform.f + transform.e * (shape_hw[0] / 2.0)
        m_lat = 111320.0
        m_lon = 111320.0 * np.cos(np.radians(lat_mid))
        return abs(transform.a) * m_lon * abs(transform.e) * m_lat
    return abs(transform.a * transform.e)


def _to_4326_geom(geom: dict, crs) -> dict:
    return geom if _is_geographic(crs) else transform_geom(crs, "EPSG:4326", geom)


def _to_4326_xy(x: float, y: float, crs) -> tuple:
    if _is_geographic(crs):
        return x, y
    g = transform_geom(crs, "EPSG:4326", {"type": "Point", "coordinates": (x, y)})
    return g["coordinates"][0], g["coordinates"][1]


# --------------------------------------------------------------------------
# Problem areas -> scouting points
# --------------------------------------------------------------------------

def _index_pixel_flags(arr: np.ndarray, index_name: str, sensitivity: float) -> dict:
    """Which pixels of one index are stressed, and the field's own reference values."""
    levels = STRESS_LEVELS[index_name]
    valid = ~np.isnan(arr)
    vals = arr[valid]
    med = float(np.median(vals)) if vals.size else float("nan")
    sigma = max(1.4826 * float(np.median(np.abs(vals - med))) if vals.size else 0.0, 0.02)  # floor: uniform field != noise
    below_norm = valid & (arr <= med - sensitivity * sigma)
    stressed = valid & (arr < levels["stress"])
    flagged = stressed | (valid & (arr < levels["watch"]) & below_norm)
    return {"arr": arr, "valid": valid, "flagged": flagged, "median": med, "sigma": sigma,
            "stress": levels["stress"], "watch": levels["watch"]}


def analyze_farm(arrays: dict[str, np.ndarray], transform, crs, sensitivity: float = 1.5,
                 min_area_m2: float = 400.0, max_areas: int = 10) -> dict:
    """
    Screens one or more crop-vigor indices of the same image and returns the stressed patches.

    arrays: {index name: array} for indices on the same grid (e.g. ndvi, ndre, ndmi from one scene).

    A patch is any contiguous group of pixels flagged by at least one index (see _index_pixel_flags). For each
    patch we record every index's mean, what share of its pixels that index flagged, and which indices found it
    (found_by = the indices that flagged at least half of its pixels). Priority:
      high   - two or more indices agree and one is below its stress threshold, or the shortfall is 3+ sigma
      medium - one index is below its stress threshold, two or more indices agree, or the shortfall is 2+ sigma
      watch  - a milder shortfall found by one index

    verdict: "problem" if any high or medium patch, "watch" if only mild patches or the field as a whole is below
    the watch level on some index, "healthy" if neither.
    """
    if not arrays:
        raise ValueError("No index results to analyse. Run the indices first.")
    bad = [n for n in arrays if n not in LOW_IS_BAD]
    if bad:
        raise ValueError(
            f"Problem-area screening needs a crop-vigor index where low values mean stress "
            f"({', '.join(sorted(LOW_IS_BAD))}). {', '.join(repr(b) for b in bad)} is not one of them."
        )
    grids = {a.shape for a in arrays.values()}
    if len(grids) != 1:
        raise ValueError("The indices must come from the same image grid to be analysed together.")
    shape_hw = next(iter(grids))

    per = {}
    for name, arr in arrays.items():
        f = _index_pixel_flags(arr, name, sensitivity)
        if int(f["valid"].sum()) < 25:
            raise ValueError("Not enough valid pixels to assess the field (heavy cloud or tiny boundary).")
        per[name] = f

    any_valid = np.zeros(shape_hw, bool)
    any_flagged = np.zeros(shape_hw, bool)
    for f in per.values():
        any_valid |= f["valid"]
        any_flagged |= f["flagged"]
    px_area = pixel_area_m2(transform, crs, shape_hw)
    field_area_m2 = float(any_valid.sum()) * px_area

    any_flagged = ndi.binary_opening(any_flagged, structure=np.ones((3, 3), bool))
    labels, n = ndi.label(any_flagged, structure=np.ones((3, 3), bool))

    areas = []
    for lab in range(1, n + 1):
        mask = labels == lab
        area_m2 = float(mask.sum()) * px_area
        if area_m2 < min_area_m2:
            continue

        per_index = {}
        for name, f in per.items():
            in_patch = mask & f["valid"]
            n_px = int(in_patch.sum())
            if n_px == 0:
                per_index[name] = {"mean": None, "field_median": round(f["median"], 3), "flagged_pct": 0.0,
                                   "severity_sigma": 0.0, "below_stress": False}
                continue
            mean_val = float(f["arr"][in_patch].mean())
            per_index[name] = {
                "mean": round(mean_val, 3), "field_median": round(f["median"], 3),
                "flagged_pct": round(float((f["flagged"] & mask).sum()) / n_px, 3),
                "severity_sigma": round((f["median"] - mean_val) / f["sigma"], 1),
                "below_stress": mean_val < f["stress"],
            }

        found_by = [name for name, v in per_index.items() if v["flagged_pct"] >= 0.5]
        if not found_by:   # a patch every index only partly flagged: credit the strongest one
            found_by = [max(per_index, key=lambda k: per_index[k]["flagged_pct"])]
        primary = max(found_by, key=lambda k: per_index[k]["severity_sigma"])
        sev = per_index[primary]["severity_sigma"]
        below_stress = any(per_index[k]["below_stress"] for k in found_by)

        if (len(found_by) >= 2 and below_stress) or sev >= 3:
            priority = "high"
        elif below_stress or len(found_by) >= 2 or sev >= 2:
            priority = "medium"
        else:
            priority = "watch"

        ys, xs = np.nonzero(mask)
        cx, cy = xy(transform, float(ys.mean()), float(xs.mean()))
        lon, lat = _to_4326_xy(cx, cy, crs)
        polys = [shape(g) for g, v in rio_shapes(mask.astype(np.uint8), mask=mask, transform=transform)]
        merged = polys[0] if len(polys) == 1 else max(polys, key=lambda p: p.area)
        deficit = per_index[primary]["field_median"] - per_index[primary]["mean"]

        areas.append({
            "area_m2": round(area_m2, 1), "area_ha": round(area_m2 / 10000.0, 3),
            "pct_of_field": round(100.0 * area_m2 / field_area_m2, 1),
            "primary_index": primary, "found_by": found_by, "indices": per_index,
            "mean_value": per_index[primary]["mean"], "field_median": per_index[primary]["field_median"],
            "deficit": round(deficit, 3), "severity_sigma": round(sev, 1),
            "impact": round(area_m2 * deficit, 1), "priority": priority,
            "check_first": CHECK_FIRST.get(primary),
            "centroid": {"lat": lat, "lng": lon},
            "geometry": _to_4326_geom(mapping(merged), crs),
        })

    areas.sort(key=lambda a: a["impact"], reverse=True)
    areas = areas[:max_areas]
    rank_order = {"high": 0, "medium": 1, "watch": 2}
    areas.sort(key=lambda a: (rank_order[a["priority"]], -a["impact"]))
    for rank, a in enumerate(areas, 1):
        a["rank"] = rank

    flagged_m2 = sum(a["area_m2"] for a in areas)
    problem_areas = [a for a in areas if a["priority"] in ("high", "medium")]
    low_fields = [name for name, f in per.items() if f["median"] < f["watch"]]
    if problem_areas:
        verdict = "problem"
        verdict_message = (f"{len(problem_areas)} problem area{'s' if len(problem_areas) != 1 else ''} "
                           f"({sum(a['area_ha'] for a in problem_areas):.2f} ha) found by "
                           f"{_names(sorted({i for a in problem_areas for i in a['found_by']}))}.")
    elif areas or low_fields:
        verdict = "watch"
        verdict_message = ("Watch: no localized problem areas." if areas else
                           "Watch: no localized problem areas, but the field as a whole is below the watch level.")
        if low_fields:
            verdict_message += f" Field median is below the watch level on {_names(low_fields)}."
    else:
        verdict = "healthy"
        verdict_message = ("Healthy: no part of the farm is below the stress thresholds, and the field median is above "
                           "the watch level on every index screened.")

    check_first = []
    for a in areas:
        if a["check_first"] and a["check_first"] not in check_first:
            check_first.append(a["check_first"])

    return {
        "summary": {
            "index": next(iter(per)) if len(per) == 1 else "multi",
            "indices": list(per),
            "verdict": verdict, "verdict_message": verdict_message,
            "sensitivity": sensitivity,
            "field_area_ha": round(field_area_m2 / 10000.0, 2),
            "flagged_area_ha": round(flagged_m2 / 10000.0, 3),
            "flagged_pct_of_field": round(100.0 * flagged_m2 / field_area_m2, 1) if field_area_m2 else 0.0,
            "area_count": len(areas),
            "problem_area_count": len(problem_areas),
            "per_index": {name: {"field_median": round(f["median"], 3), "stress_threshold": f["stress"],
                                 "watch_threshold": f["watch"], "robust_sigma": round(f["sigma"], 3),
                                 "watch_pct_of_field": round(100.0 * float(((f["arr"] < f["watch"]) & f["valid"]).sum())
                                                             / float(f["valid"].sum()), 1)}
                          for name, f in per.items()},
            "check_first": " ".join(check_first) if check_first else None,
            "note": ("These patches are stressed or differ from the rest of this field. Confirm the cause on the "
                     "ground before spending on inputs."),
        },
        "areas": areas,
    }


def _names(indices) -> str:
    names = [i.upper() for i in indices]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def find_problem_areas(arr: np.ndarray, transform, crs, index_name: str,
                       sensitivity: float = 1.5, min_area_m2: float = 400.0,
                       max_areas: int = 10) -> dict:
    """Single-index screening (kept for callers that only have one index). See analyze_farm."""
    return analyze_farm({index_name: arr}, transform, crs, sensitivity=sensitivity,
                        min_area_m2=min_area_m2, max_areas=max_areas)


def scouting_note_text(area: dict, index_name: str, obs_date: str) -> str:
    found = _names(area.get("found_by") or [index_name])
    return (f"[Scout #{area['rank']} · {area['priority']}] found by {found}. "
            f"{area['primary_index'].upper() if area.get('primary_index') else index_name.upper()} "
            f"{area['mean_value']:.2f} vs field {area['field_median']:.2f} "
            f"({area['area_ha']:.2f} ha, {area['pct_of_field']:.0f}% of field, {obs_date}). "
            f"Check: {area.get('check_first') or CHECK_FIRST.get(index_name, 'cause on the ground')}")
