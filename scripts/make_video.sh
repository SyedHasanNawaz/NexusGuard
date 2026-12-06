#!/usr/bin/env bash
set -e
D=/tmp/opencode/demo
OUT=/home/hasan/Desktop/NexusGuard/docs/NexusGuard_Demo.mp4
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
mkdir -p "$D/clips" "$D/caps"

captions=(
"NEXUSGUARD - security-first MLOps: robustness monitored as a live health metric."
"LIVE PREDICTION - submit a digit; the API returns its class, confidence and a suspicion score."
"MODEL EXPLANATION - SHAP attribution heatmap shows which pixels drove the decision."
"ATTACK SIMULATOR - a PGD perturbation fools the model on a visually unchanged input."
"DATA SHIFT - blurred inputs reach the service; accuracy drops and drift crosses the 0.25 threshold."
"LIVE ALERT - Prometheus DriftDetected fires and Alertmanager calls the retraining webhook."
"CLOSED LOOP - a challenger is trained, compared with the champion and gated before promotion."
"MODEL PROMOTION - gates pass; challenger v5 becomes the registered champion."
)

files=(00_hero 01_predict 02_shap 03_attack 04_drift 05_drift_alert 06_retrain 07_promotion)
for i in "${!files[@]}"; do
  printf '%s' "${captions[$i]}" > "$D/caps/$i.txt"
  ffmpeg -y -loglevel error -loop 1 -t 37.5 -i "$D/${files[$i]}.png" \
    -vf "scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2:color=0x091020,drawbox=y=612:h=108:color=0x0b1220@0.94:t=fill,drawtext=fontfile=$FONT:textfile=$D/caps/$i.txt:fontsize=25:fontcolor=0xE6EDF7:x=36:y=648" \
    -r 25 -c:v libx264 -preset veryfast -pix_fmt yuv420p "$D/clips/$i.mp4"
  echo "file '$D/clips/$i.mp4'" >> "$D/list.txt"
done
: > "$D/list.txt"
for i in "${!files[@]}"; do echo "file '$D/clips/$i.mp4'" >> "$D/list.txt"; done
ffmpeg -y -loglevel error -f concat -safe 0 -i "$D/list.txt" -c copy "$OUT"
ls -lh "$OUT"
