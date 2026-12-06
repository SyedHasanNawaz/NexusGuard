# NexusGuard — 5-minute demo storyboard

Target video length: **5 minutes**. Record the browser at `http://localhost:8000`
(or the live URL) with Grafana (`http://localhost:3000`) and MLflow (`http://localhost:5000`)
in adjacent tabs. Every step below is reproducible locally.

---

## 0:00–0:25 — Setup and Nexus card
- Show the **Nexus card** at the top: champion `NexusGuard-CNN-Robust v5`, robustness score
  `0.836`, drift status `normal`, explanation method `shap_gradient`.
- Point to the live Prometheus/Grafana links and the health indicator.
- Say the one-liner: *"robustness is monitored continuously, and a breach triggers a
  challenger that can only be promoted through strict gates."*

## 0:25–1:15 — Live prediction + SHAP explanation
- Click **Load sample** → **Predict**.
  Show the predicted digit and the 10-class confidence bars (≈0.99 on the true class).
- Click **Explain (SHAP)**. Show the SHAP attribution map next to the digit and call out
  the brightest pixels as the features driving the decision.
- Alternative cURL:
  ```bash
  curl -s localhost:8000/sample?index=0 | jq .image > /tmp/img.json
  curl -s -X POST localhost:8000/explain -H 'Content-Type: application/json' \
    -d "{\"image\":$(cat /tmp/img.json)}" | jq '{predicted_class,confidence,method}'
  ```

## 1:15–1:50 — Attack simulator
- Keep the same sample. Select **FGSM**, set ε = 0.30, click **Run attack**.
- Show original → adversarial canvases: visually almost identical, confidence collapses,
  and `prediction_changed: true`.
- Repeat with **PGD** and **CW** to show the proposal's three attack families.
- Point at the `detector:` value in the result: the built-in adversarial-input detector flags
  the perturbed image (suspicion ≈0.75) while a clean sample scores ≈0.004.

## 1:50–2:45 — Drift injection and alert
- In *Closed-loop self-healing*, choose `blur`, click **1 · Simulate drift**.
- Show `champion accuracy 0.9622 → 0.8689 (drop 0.0933)` and the drift score jumping
  above the `0.25` threshold with `breached: true`.
- Switch to Grafana: the drift panel crosses the threshold line; Alertmanager fires
  `DriftDetected` and posts to `/alerts/drift`.

## 2:45–3:50 — Retraining trigger
- Click **2 · Trigger retraining**. Show the returned job id and poll status
  (`running` → `completed`) via the UI or:
  ```bash
  curl -s localhost:8000/demo/job/<job-id> | jq .
  ```
- While it runs, show MLflow: a new `challenger-<timestamp>` run with candidate tag and
  the augmented training set (`data/drifted/train_augmented.npz`).
- Mention that the frozen test set's SHA-256 is checked before any evaluation.

## 3:50–4:35 — Promotion decision
- Open `reports/promotion_decision.json` (or the registry section of the UI).
- Show the gate table: clean accuracy unchanged, FGSM/PGD within the 5 pp tolerance,
  latency within budget, and drifted accuracy `0.8689 → 0.9444`.
- Show `action: promote` and the champion alias moving `v4 → v5`; refresh the Nexus card
  and show the API health endpoint reporting `model_version: 5` (hot reload).

## 4:35–5:00 — Safety / rollback and wrap-up
- Click **Rollback** once to show the alias safely returning to `v4`, then note that the
  recorded run was promoted again (or simply show the decision log with the rollback path).
- Close with the three guarantees: no test leakage, gates block regressions in every PR,
  and promotion/rollback is recorded in the registry and audit JSON files.

---

## Optional: replay everything without the UI

```bash
# 1. drift
curl -s -X POST localhost:8000/demo/simulate-drift \
  -H 'Content-Type: application/json' -d '{"shift_type":"blur"}' | jq .

# 2. retrain (closed loop)
JOB=$(curl -s -X POST localhost:8000/demo/retrain \
  -H 'Content-Type: application/json' -d '{"shift_type":"blur"}' | jq -r .job_id)
until [ "$(curl -s localhost:8000/demo/job/$JOB | jq -r .status)" != running ]; do sleep 5; done
curl -s localhost:8000/demo/job/$JOB | jq .result.decision

# 3. verify gate and registry
python scripts/evaluate_gate.py --latest
curl -s localhost:8000/health | jq .
```

If `NEXUSGUARD_API_KEY` is set, add `-H "X-API-Key: $NEXUSGUARD_API_KEY"` to each POST.
