# Inspect a folder of parts

Install the dependencies in requirements.txt and put photos of one product under three separate directories. Use similar lighting, camera angle and framing throughout.

- `normal/` contains known-good examples for patch matching. Start with four.
- `calibration/` contains other known-good parts. The benchmark used 20.
- `incoming/` contains the parts to review.

Run from the repository root.

~~~sh
python inspect_batch.py normal/ calibration/ incoming/ --output results.csv
~~~

The first run downloads DINOv2 Small unless PATCH_MODEL points to a local model. Images stay on your computer. This command does not need MVTec data.

The CSV lists each filename, anomaly score, calibration threshold and review flag. Filter for `review=yes` to find scores strictly above the threshold. By default the threshold is the largest calibration score. A score is a distance, not a probability. A low score does not establish safety. A single unusual calibration image may suppress alerts. Check calibration quality and validate performance on labeled examples before relying on the flags.

Only PNG, JPEG and WebP files directly inside each folder are included. The command checks for byte-identical copies across groups, but cannot identify re-encoded copies. It refuses to overwrite an existing CSV. Keep reports local when filenames contain sensitive information.

## Allow a few calibration alerts

If one unusual normal part sets the cutoff too high, try a second run with a small allowance.

~~~sh
python inspect_batch.py normal/ calibration/ incoming/ --max-calibration-alerts 1 --output review.csv
~~~

With 20 known-good calibration photos, allowing one alert sets the threshold to the second-highest score. If the top scores are 0.90, 0.35 and 0.32, a new score of 0.40 now triggers review. A score of 0.35 still passes without a flag. Ties can leave the allowance unused.

Choose a whole number from zero to one less than the number of calibration photos. The default is zero. The allowance applies only to calibration photos. It does not cap the incoming review queue or guarantee a future false alarm rate. Measure missed defects and false alarms on a separate labeled set before choosing a cutoff for use.
