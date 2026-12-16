# 3D printed vinyl records

Turns a WAV file into a record for a 3D printer (STL) and simulates how it will sound: first the print, then the record player. The goal is a record that sounds as close to the original as possible, without wasting resin on test prints.

![Grooves of a generated record](docs/grooves_3d.jpg)

> Everything here is simulated so far. No record from this project has been printed and played yet.

## Two ways to make a record

| Notebook | Method |
|---|---|
| `notebooks/record_pipeline.ipynb` | Adapts the sound to printer and player, checks the simulated result and corrects itself over several rounds. The groove can go side to side or up and down. |
| `notebooks/ghassaei_record.ipynb` | Rebuilds [3D Printed Record](https://www.instructables.com/3D-Printed-Record/) by Amanda Ghassaei (2012) as a comparison. Her program is ported without changes. |

Both use the same print and player simulation and the same names for their settings, so the results can be compared.

```
WAV ──> adapted WAV ──> record (STL) ──> simulated print (STL) ──> simulated player (WAV)
            ^                                                             │
            └───────────── correction (record_pipeline only) ─────────────┘
```

## Setup

Needs Python 3.12. In PowerShell:

```powershell
git clone https://github.com/SimeonBentke/vinyl-records-3D-printer.git
cd vinyl-records-3D-printer
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Use

1. Put a WAV file into `wav_input`. The notebooks are set to `test_claude.wav`. For the other recordings use `WAV_FILE = "examples/counting.wav"` or `"examples/yankee_doodle.wav"`.
2. Open a notebook from `notebooks`, for example in VS Code with the Jupyter extension, and choose the kernel `.venv`.
3. Set `WAV_FILE` and the other values in the first code cell.
4. Click **Run All**. With 30 seconds of audio this takes about 4 minutes.

The results are in `pipeline_output`, in a folder named after the WAV file:

| File | Content |
|---|---|
| `1_adapted.wav` or `1_prepared.wav` | Sound that is cut into the groove |
| `2_record.stl` | **The file for the printer** |
| `3_printed.stl` or `3_printed_detail.stl` | Simulated print, or a small piece of it |
| `4_played.wav`, `4_played_mono.wav` | What comes out of the player |

`record_pipeline.ipynb` creates one folder per round. The STL files are only kept for the best round.

## Settings

All lengths are in millimetres.

| Setting | Meaning |
|---|---|
| `DIAMETER`, `RPM` | Size and speed of the record. The speed must be one that the player has. |
| `GROOVE` | `"lateral"` (side to side) or `"vertical"` (up and down), only in `record_pipeline.ipynb` |
| `SHAPE`, `WALL_ANGLE` | `"slot"` (upright walls) or `"V"` (sloped walls) for the side to side groove, and how steep the V is. 45 degrees is like a vinyl record, but the printer blunts the bottom so that the needle sits loose. Steeper walls work better. Only in `record_pipeline.ipynb` |
| `AMPLITUDE` | Largest swing of the groove. Good cartridges are tested up to about 0.065 to 0.09 mm, so larger values may not play on a real needle. |
| `DEPTH` | Depth of the silent groove |
| `LOUDNESS`, `AMPLIFY_DB` | How hard the sound is pushed towards the largest swing |
| `PIXEL`, `LAYER`, `ANTIALIASING` | Resolution of the printer |
| `BLUR`, `EDGE_NOISE` | Inaccuracy of the print (assumptions) |
| `NEEDLE_WEIGHT`, `NEEDLE_RADIUS` | Player |
| `ROUNDS` | Number of correction rounds, only in `record_pipeline.ipynb` |

The default printer is a Formlabs resin printer with 50 µm pixels and 25 µm layers, the player a Medion MD 82821.

## Scores

Every result is compared with the original. 1 means identical.

- **waveform**: how well the sound wave matches between 90 and 3000 Hz
- **sound**: how well the loudness over time and pitch matches in the same range, closer to what the ear notices
- **full_range**: the same from 50 Hz to 10 kHz

![Original, perfect STL and simulated result](docs/result.png)

## Limits of the simulation

- Blur and edge noise of the printer and the size of the needle are assumptions.
- The simulated needle can move as far as it wants. It does not show when a real needle would lose the groove because the swing is too large.
- Warping, shrinking, dust and wear are not simulated.

## Folders

```
notebooks/
  record_pipeline.ipynb   optimized record, all steps
  ghassaei_record.ipynb   record after Amanda Ghassaei, all steps
src/
  record_common.py        settings, STL and WAV files
  wav_optimize.py         step 1: adapts the sound, also calculates the scores
  wav_to_stl.py           step 2: creates the record
  print_sim.py            step 3: simulates the print
  stl_to_wav.py           step 4: simulates the player
  pipeline.py             runs the steps in rounds, diagrams
  ghassaei_record.py      port of the original programs
  ghassaei_pipeline.py    print and player for these records
  viewer.py               3D view with unlimited zoom
wav_input/                put your WAV files here, sources in its README
  test_claude.wav         test recording of the notebooks
  examples/               a counting voice and a song
docs/                     pictures for this page
LICENSES/                 licence of the ported program
pipeline_output/          results, not in git
```

## Licence

`src/ghassaei_record.py` is a port of [3DPrintedRecord](https://github.com/amandaghassaei/3DPrintedRecord) by Amanda Ghassaei and is under the GNU General Public License, version 3 or later (`LICENSES/GPL-3.0.txt`). No licence has been chosen for the rest of the code yet.

The sources and licences of the recordings are in [wav_input/README.md](wav_input/README.md).
