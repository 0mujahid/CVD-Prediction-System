# CardioCheck CVD classifier

A Flask website with an animated CVD landing screen, guided health profile, model prediction, and browser-session history. It derives BMI, waist-to-height ratio, pulse pressure, and mean arterial pressure, then saves completed checks to a local SQLite database so the same browser session can review them later.

## Run locally

Use Python 3.10–3.13. The model was saved with scikit-learn 1.6.1; the requirements pin that version and include CatBoost, which the saved classifier needs. From this folder:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install -r requirements.txt
python app.py
```

On macOS with the project's existing Anaconda environment, you can also start it with `./run.sh`. The launcher selects the project virtual environment or active Conda Python, includes the bundled CatBoost dependency, and uses port 5002 by default (override with `PORT=5003 ./run.sh`).

Then open <http://127.0.0.1:5000>. The landing page has a “Start my CVD check” button and a scroll cue to move smoothly to the health form. Completed checks appear in “Saved CVD checks” below the form.

The landing page is a scroll-driven 3D scene (`static/cinema.js`, `static/heart-scene.js`) built with Three.js, with Lenis for smooth scrolling; both load from the jsDelivr CDN along with Google Fonts. The heart is the public-domain (CC0) "Human Heart 3d Model" by Sourav Pan from NIH 3D (entry 3DPX-022787), stored in `static/models/heart.glb`; `heart-color.jpg` and `heart-rough.jpg` are repainted tissue textures made from its original texture. Without internet access or WebGL2, the page falls back to the static heart image and the scroll chapters still work.

The model file is stored at `models/CVD_Risk_Classification_Model_Advanced.pkl`. To use a different copy, set `CVD_MODEL_PATH` to its path before starting the app.

Saved check details and a signing key are stored under `instance/`. Each browser session has its own history, and sessions last up to 30 days. The app does not have user accounts; avoid running it on a shared or public server with real health data.

## Model notes

The app submits the model's recorded feature names as a pandas DataFrame. Categorical inputs are passed through as selected, and the fitted encoder handles categories. The saved label encoder maps the model classes to `Risk` and `Safe`, and the app displays those labels with the model's class scores. Scores are model outputs, not a medical diagnosis or a clinical probability guarantee.
