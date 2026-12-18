# Detection Zone and Counting Line Setup

Use `setup_detection_zone_and_line.py` on the Raspberry Pi to select a camera
frame, draw the detection polygon and counting line, and save their coordinates.

## Run

From the project directory:

```bash
python3 setup_detection_zone_and_line.py
```

By default, the utility reads `image_size` from `counting_config.json` and saves
the result to `detection_zone_and_line.json` beside the script. Paths can be
overridden:

```bash
python3 setup_detection_zone_and_line.py \
  --config /path/to/counting_config.json \
  --output /path/to/detection_zone_and_line.json
```

You can also use any other JSON config that contains a top-level `image_size`
field, including `detection_config.json` or `config.json`:

```bash
python3 setup_detection_zone_and_line.py \
  --config /path/to/config.json \
  --output-only
```

`--output-only` (or `--no-update-config`) saves the polygon and line only to
`detection_zone_and_line.json`. It does not change the input config. Without
this option, the utility also updates `detection_zone.points` and
`counting.line` when those objects exist in the selected counting config.

`--input` and `-i` are aliases for `--config`.

Run it in a graphical desktop session because it opens a camera preview window.

## Controls

### Live camera preview

- Press **`n`** to skip the next 10 camera frames.
- Press **`c`** to select and freeze the current frame for drawing.
- Press **`q`** to quit without saving.

### Frozen frame

- Press **`p`** to start drawing the detection polygon. Left-click each vertex,
  then press **Enter** to finish. A polygon needs at least three points.
- Press **`L`** to start drawing the counting line. Left-click its two endpoints.
- **Right-click** to undo the most recently added point.
- Press **`s`** to save. Both a completed polygon and a two-point line are
  required.
- Press **`q`** to quit without saving.

## Saved coordinates

The coordinates you draw are mapped from the actual camera stream size to
`image_size` in the selected input config. Pressing **`s`** saves a standalone
`detection_zone_and_line.json` with the target dimensions:

```json
{
  "image_size": [1280, 1280],
  "detection_zone": {
    "points": [[100, 100], [1000, 100], [1000, 900], [100, 900]]
  },
  "line": [[550, 100], [550, 900]]
}
```

The dimensions and example coordinates above are illustrative; the utility
writes the configured target size and scaled points you select. If the camera's
actual stream size differs from the configured size, the utility scales the
coordinates before saving so they align with the counting script's configured
image dimensions.

By default, pressing **`s`** also updates `detection_zone.points` and
`counting.line` in the selected counting config. Use `--output-only` to prevent
any input-config modifications.
