-- Analysis history and problem tracking.
--
-- Every "Analyze farm" run is its own analysis (never overwritten): the indices it used, the verdict (healthy / watch /
-- problem), and the problem areas it found. The areas are stored with the analysis, so the history stays readable even
-- after the satellite rasters are gone from memory.
--
-- A problem is a persistent thread that follows one patch of ground across analyses and visits. Each analysis adds a
-- reading (the index means inside the patch), so the progress of a problem can be seen over time. A farm manager can
-- record a solution and any number of visits; progress is worked out from the readings after the solution.

CREATE TABLE analyses (
  id uuid PRIMARY KEY,
  boundary_id uuid NOT NULL REFERENCES boundaries ON DELETE CASCADE,
  obs_date text NOT NULL,
  source text NOT NULL,
  scene_id text,
  indices text[] NOT NULL,
  sensitivity double precision NOT NULL,
  min_area_m2 double precision NOT NULL,
  verdict text NOT NULL,                 -- healthy | watch | problem
  summary jsonb NOT NULL,
  areas jsonb NOT NULL,
  created_by text,
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX analyses_boundary ON analyses (boundary_id, created_at DESC);

CREATE TABLE problems (
  id uuid PRIMARY KEY,
  boundary_id uuid NOT NULL REFERENCES boundaries ON DELETE CASCADE,
  first_analysis_id uuid REFERENCES analyses ON DELETE SET NULL,
  primary_index text NOT NULL,           -- the index that shows this problem most clearly (for progress)
  state text NOT NULL DEFAULT 'open',    -- open | treated | closed
  priority text NOT NULL,
  geometry jsonb NOT NULL,               -- latest outline, EPSG:4326
  centroid_lat double precision NOT NULL,
  centroid_lng double precision NOT NULL,
  area_ha double precision NOT NULL,
  found_by text[] NOT NULL,              -- indices that flagged it at last sighting
  baseline double precision,             -- primary index mean when first flagged
  solution text,
  solution_at timestamptz,
  solution_by text,
  solution_baseline double precision,    -- primary index mean when the solution was recorded
  closed_at timestamptz,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX problems_boundary ON problems (boundary_id, state);

CREATE TABLE problem_readings (
  id bigserial PRIMARY KEY,
  problem_id uuid NOT NULL REFERENCES problems ON DELETE CASCADE,
  analysis_id uuid NOT NULL REFERENCES analyses ON DELETE CASCADE,
  obs_date text NOT NULL,
  flagged boolean NOT NULL,              -- the analysis still flagged this patch
  priority text,
  indices jsonb NOT NULL,                -- {index: mean value inside the patch}
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (problem_id, analysis_id)
);
CREATE INDEX problem_readings_problem ON problem_readings (problem_id, obs_date);

CREATE TABLE problem_visits (
  id uuid PRIMARY KEY,
  problem_id uuid NOT NULL REFERENCES problems ON DELETE CASCADE,
  visited_on text NOT NULL,
  visited_by text,
  note text,
  solution text,                         -- set when a solution was applied on this visit
  outcome text,                          -- improved | same | worse | resolved (as seen on the ground)
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX problem_visits_problem ON problem_visits (problem_id, visited_on);

-- Scouting notes belong to the analysis that made them; a new analysis starts a fresh set.
ALTER TABLE annotations ADD COLUMN analysis_id uuid REFERENCES analyses ON DELETE SET NULL;
CREATE INDEX annotations_analysis ON annotations (analysis_id);
