# NEXUS-CORE Mobile Test App

## What it is

A small FastAPI web app with a responsive browser interface. Open the service URL in Chrome on Android or any desktop browser.

## Run locally

Install the app and training extras:

```bash
python -m pip install -e ".[app,training]"
uvicorn nexus_core.web_app:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`. On a phone, use the deployed service URL or the computer's reachable LAN address.

## Test flow

1. Tap **Train model**. This trains a small transition predictor on generated synthetic simulator episodes.
2. Edit moisture, light and growth values and choose an action.
3. Tap **Predict + compare**. The app compares model prediction with the simulator's synthetic next state.
4. Browser-side history is sent with each request; the app computes a rolling summary from up to five recent observations.
5. Reset clears the browser-side episode history and test values.

## API

- `GET /api/health`: model readiness and last training metrics.
- `POST /api/train`: train the demo model (1–50 epochs).
- `POST /api/step`: predict and compare against the synthetic simulator.

## Important limits

- This is a numerical transition-model test interface, not a chat interface or a general-purpose language model.
- Training data is synthetic and models a simplified toy environment; it is not biological advice.
- The trained weights are held in server memory and reset when the service restarts.
- Browser history is client-provided and local to that browser tab; this is a demo, not secure multi-user persistent memory.
- No device-control permissions or external actions are exposed.
