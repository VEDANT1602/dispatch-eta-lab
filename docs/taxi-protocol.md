# Reproducing the green taxi comparison

The target is minutes from meter engagement to disengagement for a recorded NYC green taxi trip. The prediction is made at pickup. TLC publishes the meter timestamps and pickup zone in its monthly files. There is no observation of a request time, a rider's wait for pickup, or a destination the driver knew in advance. [TLC trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) · [Green trip data dictionary](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_green.pdf)

## Which trips counted

| File | Use | Published rows | Pickup outside month or missing | Missing or nonpositive duration after pickup check | Still running at next split | Included |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| May 2024 | Fit | 61,003 | 9 | 53 | 0 | 60,941 |
| June 2024 | Fit | 54,748 | 13 | 54 | 12 | 54,669 |
| July 2024 | Calibrate | 51,837 | 26 | 58 | 11 | 51,742 |
| August 2024 | Score | 51,771 | 20 | 53 | N/A | 51,698 |

Each row is a published trip record. The source has no documented unique trip ID, so the unit is the record as published. Pickup must fall in the named month and drop-off must follow pickup. Training rides must finish before July 1 and calibration rides before August 1, using local meter time. For the August retrospective score, a ride picked up in August can finish in September. This simulates label availability at drop-off. A historical monthly file cannot measure the reporting lag of a live system.

Unknown or out-of-range pickup zones stay in the sample under code zero. In August this includes 151 trips. Positive durations have no upper cutoff in the headline result. A separate sensitivity calculation reports the same frozen forecasts on trips of at most 180 minutes. No threshold is applied when the passenger boards. [Row counts and hashes](../reports/tlc/metrics.json)

## What each model gets

All three use the same 115,610 training rides. The simplest predictor gives every ride the training median. The second looks up the median for the pickup zone, hour and weekend flag. A cell needs 20 historical rides. Sparse cells fall back to the zone and hour, then the zone, then the citywide median.

XGBoost gets the pickup zone as a training-fitted one-hot encoding, and the hour and weekday as sine/cosine pairs. Unseen zone codes don't add columns. The regressor fits absolute error using 150 depth-five histogram trees, learning rate 0.08, one CPU worker and seed 73. The pipeline has no model search. Recorded drop-off zone, meter distance and fare never enter the input matrix. It reads the drop-off timestamp only to compute the label and check maturity. [Implementation](../dispatch_eta/taxi.py)

## How the bound is scored

For each model, sort the 51,742 July residuals (actual duration minus point estimate). Take the 46,569th value, the order statistic at `ceil(0.90 × (n + 1))`. Add it to each August point estimate and clip the result at zero. A positive residual means the passenger rode longer than forecast. The July residuals are signed because only the upper end of the quote matters here.

Mean absolute error scores the point prediction. Coverage counts rides that end at or before the upper bound. The output also sums minutes over the bound and minutes of unused allowance across *all* rides. The calibration level of 90% is a target. A later month can have a different mix of rides or connected events, so the observed July residual ranks needn't generalize to August or to a specific neighborhood. One test month also leaves seasonal differences unresolved.

The checked-in CSV contains daily counts and sums for each model. Dividing a day's absolute error sum by its trip count reproduces the figure. For the monthly scores, sum the numerators and counts across days before dividing. The model, calibration and sensitivity scores can all be regenerated from the four pinned source files without a login. [Daily output](../reports/tlc/daily.csv) · [Download manifest](../data/tlc-sources.json)
