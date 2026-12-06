#!/usr/bin/env bash
set -e
D=/tmp/opencode/demo
OUT=/home/hasan/Desktop/NexusGuard/docs/NexusGuard_Demo.mp4
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
DUR=22
mkdir -p "$D/hq" "$D/caps"
printf '●' > "$D/cursor.txt"

# generated upbeat pad (mp3 supplied by user was empty)
ffmpeg -y -loglevel error -f lavfi \
  -i "aevalsrc='0.11*sin(2*PI*261.63*t)+0.08*sin(2*PI*329.63*t)+0.07*sin(2*PI*392.00*t)':s=44100:d=32" \
  -af "afade=t=in:st=0:d=1,afade=t=out:st=29:d=3" -c:a pcm_s16le "$D/music.wav"

# file|crop width|height|x|y|caption
specs=(
"00_hero|980|551|0|0|NEXUSGUARD - robustness as a live health metric."
"01_predict|980|551|0|300|LIVE PREDICTION - class, confidence and adversarial suspicion in one call."
"02_shap|980|551|0|620|SHAP EXPLANATION - the attribution heatmap shows why the model decided."
"03_attack|490|551|490|300|ATTACK SIMULATOR - PGD fools the model on a visually unchanged digit."
"04_drift|980|551|0|1050|DATA SHIFT - drift crosses the 0.25 threshold and the Nexus card flags a breach."
"05_drift_alert|1000|562|0|110|LIVE ALERT - Prometheus DriftDetected fires and calls the webhook."
"06_retrain|980|551|0|1050|CLOSED LOOP - challenger trained, gated against champion, then promoted or retained."
"07_promotion|1000|562|0|240|MODEL PROMOTION - gates pass; challenger v5 becomes the champion."
)

: > "$D/hq/list.txt"
i=0
for spec in "${specs[@]}"; do
  IFS='|' read -r name cw ch cx cy caption <<< "$spec"
  printf '%s' "$caption" > "$D/caps/hq_$i.txt"
  ffmpeg -y -loglevel error -loop 1 -t "$DUR" -i "$D/$name.png" \
    -vf "crop=$cw:$ch:$cx:$cy,scale=1280:720,zoompan=z='min(zoom+0.0006,1.22)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s=1280x720:fps=25,drawbox=y=610:h=110:color=0x0b1220@0.95:t=fill,drawtext=fontfile=$FONT:textfile=$D/caps/hq_$i.txt:fontsize=26:fontcolor=0xE6EDF7:x=36:y=646,drawtext=fontfile=$FONT:textfile=$D/cursor.txt:fontsize=30:fontcolor=white@0.9:x='520+150*sin(t*0.7)':y='330+90*cos(t*0.55)',fade=t=in:st=0:d=0.6,fade=t=out:st=21.4:d=0.6" \
    -r 25 -c:v libx264 -preset veryfast -pix_fmt yuv420p "$D/hq/$i.mp4"
  echo "file '$D/hq/$i.mp4'" >> "$D/hq/list.txt"
  i=$((i+1))
done

TOTAL=$(( DUR * ${#specs[@]} ))
ffmpeg -y -loglevel error -f concat -safe 0 -i "$D/hq/list.txt" \
  -stream_loop -1 -i "$D/music.wav" \
  -filter:a "volume=0.5,afade=t=in:st=0:d=1,afade=t=out:st=$((TOTAL-3)):d=3" \
  -t "$TOTAL" -c:v copy -c:a aac -b:a 192k -shortest "$OUT"
ffprobe -v error -show_entries format=duration,size -of default=noprint_wrappers=1 "$OUT"
