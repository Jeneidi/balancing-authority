# Plan for version 2, written before the final test was opened

## Where version 1 stood
Version 1 averaged 4.99% error on three grids (January to June 2026). The grid operators' own forecasts averaged 3.35%.
Its weak points: one city of weather per grid, nine inputs, one fit, and no fair issue time.
I reran the old code and got the same numbers (FPL 5.28%, DUK 5.05%, TVA 4.63%).

## The job
At 10:00 local time, forecast every hour of the next day for eleven US grids. Two forecasts:
- **own**: no operator input.
- **combined**: also reads the operator's forecast for that day.

What counts as known at 10:00: demand for hours that ended by 08:00, and weather forecasts made 48 hours before the hour they
describe. The combined forecast needs the operator's number at that time. ~~The operator has it.~~ (Struck out
after the test: the data does not say when each operator made its forecast.) The public gets it from EIA only on the morning of the target day, unless the operator posts it earlier on its own site.

## Data split
- **Development: everything before July 2026.** All choices were made here, including January to June 2026, the old test.
- **Final test: July 1 to December 27, 2026.** Not used for any choice. To check that the file existed I printed its first 16 rows,
  which belong to AECI, a grid that is not in this project. Nothing else in it was looked at.
- Models are refitted on the first of each month with days already over, as they would be in use. So later test months are forecast
  by models that have trained on earlier test months. The method itself does not change.

## Main measure
Mean absolute percentage error per grid, then the plain average over eight grids. The change is **combined minus operator**, on the
same hours, with a 95% range from redrawing whole calendar weeks for all grids together (10,000 draws).

Three of the eleven grids never count in the headline, decided on development data:
- SWPP and CISO: the operator's number is about 11% and 9% away from demand all year. It measures something else, so beating it is easy.
- SOCO: the operator's number follows real demand to within 0.3% once a fixed offset is removed. No forecast made a day ahead does that.

Hours with no operator number, or one more than 50% away from demand, are left out for every forecast. That helps the operators.

## What counts as a win
1. Combined beats the operators' published forecast, and the 95% range is below zero.
2. Combined also beats the best simple rival: the operator's number with its average error at that hour over the last 28 days removed.
   Anyone can do that in one line, so beating only the raw number is not enough.
Also reported either way: own against the operators, own against version 1, one plain ridge regression with the same inputs, and
how often the 90% ranges hold (target: 88% to 92% on average).

## Frozen method
Six models per grid: a ridge regression per hour of day, a small neural network and boosted trees, each with and without the operator's
number. They are averaged with more weight on models with small errors over recent days (half-life 10 days, power 10). Ranges come from the
last 60 days of errors at that hour and adapt when they miss too often. The code at this commit is the frozen method.

Development scores for July 1, 2025 to June 29, 2026: operators 2.84%, operators with bias removed 2.25%, one ridge 1.92%, own 2.63%,
combined 1.83%, version 1 5.13%. These are optimistic: the choices were made on these months.

## Limits set in advance
No model calls and no paid services. Spend cap $0. If the final test is used to change the method, that will be said here.

## Outcome, added after the test

Run once on December 30, 2026. The method was not changed afterwards. Both win conditions were met: combined against the operators -0.85 points
(95% range -0.91 to -0.79), and against the operators with bias removed -0.25 (-0.30 to -0.20). Full tables are in README.md.
