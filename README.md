# DATAVERSE
Reproducible pipeline for detecting and repairing errors in the flight training data (airborne time prediction),
Polimi Data Quality Challenge. Team submission: DATAVERSE.

## Rebuild the last submitted `cleaned_train.csv`
```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
# put the challenge file train.csv in this folder, then:
python clean.py train.csv cleaned_train.csv      # deterministic, no manual edits, ~10 s
python make_submission.py cleaned_train.csv      # creates submission.zip for Codabench
```
`cleaned_train.csv` has 10 684 rows x 37 columns (same rows, same IDs and columns as `train.csv`).
MD5 of the expected output: `b0c1cddd8721a94145e67c85ca1f30fe`

## What the pipeline does (`clean.py`)
1. **Text noise** in airport codes (spaces, tabs, case, punctuation, doubled/dropped letters) -> normalised and matched to valid codes with a one-edit rule.
2. **Reference tables learned from the data**: airport code -> name/lat/lon/elevation/UTC offset/DST rule/timezone; (departure, arrival) -> route miles (mode over plausible values).
3. **Missing airports**: an `Unknown` arrival is recovered from departure + route miles (exact match to the pair table, or great-circle distance with origin coordinates fitted to the data), time zone/coordinates when they survive, and flight-number history; a missing departure is recovered from arrival + route miles.
4. **Dependent columns rebuilt** from their determinants: arrival attributes from the airport code, `route_miles` from the airport pair, aircraft attributes from the registration, `airline` from `airline_code`, `planned_departure_hour` from `planned_departure_hhmm`.
5. **Duplicates are kept** (each row's cells may be scored). In every duplicate group one row is the original and the others are poisoned copies (target shifted by +-20 min and/or zeroed weather). Zeroed weather blocks become missing and are filled from the group; the original target level is the one with no zeroed-weather row (structural rules break remaining ties).
6. **Target outliers** (0 min, or more than 110 min from the route median) are replaced by a LightGBM prediction trained only on trusted rows (features: scheduled block time, distance, route, season, aircraft, weather).
7. Values that cannot be known are left missing, never guessed.
