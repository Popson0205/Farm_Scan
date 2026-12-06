"""Analysis history, the healthy verdict, multi-index attribution, and problems followed across analyses and visits.

Each test loads synthetic index rasters into the result cache (as a real "Run all indices" would) and calls the API."""
import json
import uuid

import numpy as np
import pytest
from fastapi.testclient import TestClient
from rasterio.transform import from_origin

import main

client = TestClient(main.app)
TRANSFORM = from_origin(300000, 1000000, 10, 10)     # 10 m pixels, UTM 32N (Abuja)
CRS = "EPSG:32632"
POLY = {"type": "Polygon", "coordinates": [[[7.40, 9.07], [7.41, 9.07], [7.41, 9.08],
                                              [7.40, 9.08], [7.40, 9.07]]]}


def field(base, seed=1, size=200, noise=0.015):
    rng = np.random.default_rng(seed)
    return (base + rng.normal(0, noise, (size, size))).astype(np.float32)


def new_farm() -> str:
    r = client.post("/api/boundary", data={"name": f"Analysis farm {uuid.uuid4().hex[:6]}", "geojson": json.dumps(POLY)})
    assert r.status_code == 200, r.text
    return r.json()["boundary_id"]


def load(bid, scene, obs_date, **indices):
    """Put one image's indices in the result cache, the way 'Run all indices' does."""
    for name, arr in indices.items():
        main._RESULT_CACHE[f"{bid}:{name}"] = {
            "array": arr, "transform": TRANSFORM, "crs": CRS, "obs_date": obs_date, "source": "live",
            "scene_id": scene, "index": name, "label": name, "stats": {}, "png_bytes": b"", "overlay_bounds": None}


def healthy_image(seed=1):
    return dict(ndvi=field(0.72, seed), ndre=field(0.35, seed + 1), ndmi=field(0.30, seed + 2))


def analyse(bid, notes=False, sensitivity=1.5):
    r = client.post("/api/analyses", data={"boundary_id": bid, "index": "ndvi", "sensitivity": sensitivity,
                                           "create_scouting_notes": "true" if notes else "false"})
    assert r.status_code == 200, r.text
    return r.json()


def problems(bid, include_closed=False):
    return client.get("/api/problems", params={"boundary_id": bid, "include_closed": str(include_closed).lower()}).json()["problems"]


# ------------------------------------------------------------------ verdicts and thresholds

def test_healthy_farm_says_so_instead_of_staying_silent():
    bid = new_farm()
    load(bid, "S1", "2026-08-01", **healthy_image())
    res = analyse(bid)
    assert res["verdict"] == "healthy"
    assert res["areas"] == []
    assert res["summary"]["verdict_message"].startswith("Healthy")


def test_a_patch_is_found_by_every_index_that_shows_it():
    bid = new_farm()
    img = healthy_image()
    img["ndvi"][40:70, 40:70] = 0.40       # stressed in NDVI (below the 0.45 watch level, clearly below the field)
    img["ndre"][40:70, 40:70] = 0.12       # and in NDRE (below its 0.15 stress level)
    load(bid, "S1", "2026-08-01", **img)
    res = analyse(bid)
    assert res["verdict"] == "problem"
    assert len(res["areas"]) == 1
    a = res["areas"][0]
    assert sorted(a["found_by"]) == ["ndre", "ndvi"]
    assert a["priority"] == "high"                       # two indices agree and one is below its stress level
    assert a["indices"]["ndmi"]["flagged_pct"] == 0.0    # NDMI looked fine there
    assert "NDVI" in res["summary"]["verdict_message"] and "NDRE" in res["summary"]["verdict_message"]


def test_absolute_stress_threshold_flags_a_stressed_field_with_no_relative_outlier():
    """A uniformly stressed field has no patch that stands out from the rest, so a relative test alone finds nothing.
    The absolute stress level still flags it."""
    bid = new_farm()
    img = healthy_image()
    img["ndvi"] = field(0.25, seed=9)                    # whole field below the NDVI stress level of 0.30
    load(bid, "S1", "2026-08-01", **img)
    res = analyse(bid)
    assert res["verdict"] == "problem"
    assert res["areas"] and res["areas"][0]["found_by"] == ["ndvi"]


def test_field_below_watch_level_is_watch_not_healthy():
    bid = new_farm()
    img = healthy_image()
    img["ndvi"] = field(0.40, seed=5)                    # no stressed patch, but the whole field is below 0.45
    load(bid, "S1", "2026-08-01", **img)
    res = analyse(bid)
    assert res["verdict"] == "watch"
    assert "below the watch level" in res["summary"]["verdict_message"]


# ------------------------------------------------------------------ history: every run is kept

def test_each_run_is_a_new_analysis_and_earlier_ones_are_kept():
    bid = new_farm()
    load(bid, "S1", "2026-07-01", **healthy_image(1))
    first = analyse(bid)
    img = healthy_image(2)
    img["ndvi"][60:90, 60:90] = 0.38
    load(bid, "S2", "2026-08-01", **img)
    second = analyse(bid)
    assert first["id"] != second["id"]
    history = client.get("/api/analyses", params={"boundary_id": bid}).json()["analyses"]
    assert [h["id"] for h in history] == [second["id"], first["id"]]      # newest first, nothing overwritten
    old = client.get(f"/api/analyses/{first['id']}", params={"boundary_id": bid})
    assert old.status_code == 200 and old.json()["verdict"] == "healthy"
    assert client.get(f"/api/analyses/{uuid.uuid4()}", params={"boundary_id": bid}).status_code == 404


# ------------------------------------------------------------------ problems followed across analyses

def test_a_patch_stays_one_problem_across_analyses_and_shows_when_it_clears():
    bid = new_farm()
    img = healthy_image(3)
    img["ndvi"][50:80, 50:80] = 0.40
    load(bid, "S1", "2026-07-01", **img)
    analyse(bid)
    load(bid, "S2", "2026-07-16", **{**img, "ndvi": img["ndvi"].copy()})
    analyse(bid)
    ps = problems(bid)
    assert len(ps) == 1, ps                               # the same patch, not two problems
    assert len(ps[0]["readings"]) == 2 and all(r["flagged"] for r in ps[0]["readings"])

    load(bid, "S3", "2026-08-01", **healthy_image(4))    # the patch recovered
    analyse(bid)
    ps = problems(bid)
    assert len(ps) == 1 and ps[0]["readings"][-1]["flagged"] is False
    assert ps[0]["progress"]["progress"] == "resolved"


def test_solution_starts_a_new_baseline_and_visits_can_repeat():
    bid = new_farm()
    img = healthy_image(5)
    img["ndvi"][50:80, 50:80] = 0.25                     # stressed
    load(bid, "S1", "2026-07-01", **img)
    analyse(bid)
    (p,) = problems(bid)
    assert p["state"] == "open"

    v = client.post(f"/api/problems/{p['id']}/visits", data={
        "boundary_id": bid, "note": "Yellowing, poor emergence at the south edge", "solution": "Top-dress 40 kg N/ha",
        "outcome": "same", "visited_on": "2026-07-03"})
    assert v.status_code == 200, v.text
    after = v.json()
    assert after["state"] == "treated" and after["solution_baseline"] == pytest.approx(0.25, abs=0.02)
    assert len(after["visits"]) == 1

    img2 = healthy_image(6)
    img2["ndvi"][50:80, 50:80] = 0.40                    # the patch has improved since the solution
    load(bid, "S2", "2026-07-20", **img2)
    analyse(bid)
    (p,) = problems(bid)
    assert p["progress"]["progress"] == "improving"
    assert p["progress"]["change"] == pytest.approx(0.15, abs=0.03)

    for note in ("Walked it again: greener", "Stand is filling in"):      # as many visits as wished
        r = client.post(f"/api/problems/{p['id']}/visits", data={"boundary_id": bid, "note": note, "outcome": "improved"})
        assert r.status_code == 200
    (p,) = problems(bid)
    assert len(p["visits"]) == 3

    assert client.post(f"/api/problems/{p['id']}/close", data={"boundary_id": bid}).status_code == 200
    assert problems(bid) == []                            # closed problems leave the open list
    assert len(problems(bid, include_closed=True)) == 1


def test_visit_validation():
    bid = new_farm()
    img = healthy_image(7)
    img["ndvi"][50:80, 50:80] = 0.25
    load(bid, "S1", "2026-07-01", **img)
    analyse(bid)
    (p,) = problems(bid)
    url = f"/api/problems/{p['id']}/visits"
    assert client.post(url, data={"boundary_id": bid, "outcome": "bogus", "note": "x"}).status_code == 400
    assert client.post(url, data={"boundary_id": bid}).status_code == 400
    assert client.post(url, data={"boundary_id": bid, "note": "x", "visited_on": "nope"}).status_code == 400


# ------------------------------------------------------------------ scouting notes belong to their analysis

def test_scouting_notes_are_fresh_for_each_analysis_and_people_notes_stay():
    bid = new_farm()
    img = healthy_image(8)
    img["ndvi"][50:80, 50:80] = 0.25
    load(bid, "S1", "2026-07-01", **img)
    first = analyse(bid, notes=True)
    client.post("/api/annotations", data={"boundary_id": bid, "lat": 9.075, "lng": 7.405,
                                          "comment": "Gate is locked, use the north track", "author": "Ada"})

    img2 = healthy_image(9)
    img2["ndvi"][100:130, 100:130] = 0.25
    load(bid, "S2", "2026-08-01", **img2)
    second = analyse(bid, notes=True)

    notes = client.get(f"/api/annotations/{bid}").json()["annotations"]
    scout = [n for n in notes if n["author"] == "FarmScan scout"]
    assert len(scout) == len(second["areas"])            # only the latest analysis's scouting notes are on the map
    assert all(n["analysis_id"] == second["id"] for n in scout)
    assert first["areas"] and second["areas"]
    assert any(n["comment"] == "Gate is locked, use the north track" for n in notes)
