# NYC taxi ride duration at pickup

Across 51,698 NYC green taxi trips in August 2024, XGBoost's mean absolute error was 12.76 minutes. A table of historical pickup-zone and time medians came within 1.33 seconds of that figure. XGBoost had the smaller error on 16 of the 31 days. [Daily results](reports/tlc/daily.csv)

![Daily August errors for the two models nearly coincide. Both July-calibrated bounds fall below 90 percent coverage on several days.](reports/tlc/august.png)

I wanted an ETA a driver could calculate when the meter starts, using just the pickup zone and the clock. The files record where the ride ended and how far it went. Feeding either field to the model would answer an easier question than the driver faced. I used four months of green taxi records published by the New York City Taxi and Limousine Commission. [Trip records and documentation](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)

## What would the rider have been quoted?

I fitted the models on May and June trips, then used July to pick a time allowance for each model. The goal was to quote an upper duration long enough for 90% of rides. Both the model and its allowance stayed fixed through August.

| Forecast at pickup | Mean absolute error | July allowance | August rides within quoted duration |
| --- | ---: | ---: | ---: |
| One median for every trip | 13.25 min | 14.97 min | 45,946 / 51,698 (88.87%) |
| Median by pickup zone and time | 12.78 min | 13.48 min | 46,296 / 51,698 (89.55%) |
| XGBoost | 12.76 min | 13.86 min | 46,230 / 51,698 (89.42%) |

I'd keep the lookup table as the benchmark for another month. The tree came close to it on both measures, and 66 fewer rides finished within its quoted duration. These are retrospective quotes. The records tell us when passengers arrived. They don't tell us how passengers would respond to seeing a quote.

One detail changes how I read the error. August contained 271 positive meter durations longer than three hours. Those records account for 44.72% of XGBoost's total absolute error. They're included above. Scoring just the 51,427 shorter records takes the tree's mean error to 7.09 minutes and the lookup table's to 7.12. The source doesn't tell us which long readings were genuine. [Counts and unrounded scores](reports/tlc/metrics.json) · [Eligibility rules and feature definitions](docs/taxi-protocol.md)

## Reproduce the August results

Use Python 3.11 in a fresh virtual environment. The first run downloads four public Parquet files, about 5.3 MB combined. Each download must match its recorded SHA-256. Later runs can use the cache offline. [Source files and hashes](data/tlc-sources.json)

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m dispatch_eta.taxi --download --out runs/tlc
python -m dispatch_eta.taxi_figure --results runs/tlc
```

## A separate delivery experiment

For the delivery case I wanted to know what a fixed interval does when routes slow down suddenly. I introduced a delay halfway through a fictional test stream. The XGBoost two-sided interval covered 812 of the first 900 deliveries and 80 of the next 900. You can rerun it with `python -m dispatch_eta demo --out runs/delivery`. This experiment uses generated orders and an explicit cost per minute of lateness or slack. The taxi results above use observed trips and a one-sided upper bound. [Delivery case study](reports/case-study.md) · [Method and source credits](docs/protocol.md) · [Synthetic data card](data/DATA_CARD.md)

The repository code and its simulated delivery data use the [MIT license](LICENSE). The NYC Taxi and Limousine Commission publishes the trip records under the city's open-data terms. [NYC Open Data FAQ](https://www.nyc.gov/opendata/get-started/FAQs)
