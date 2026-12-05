# SLOs, error budgets and burn-rate alerts

A service level objective is a target for a service level indicator over a window, for example 99.9 percent of requests succeed over 30 days.

## Error budgets

The error budget is the allowed unreliability: with a 99.9 percent target, 0.1 percent of requests in the window may fail. When the budget is spent, teams slow feature releases and prioritize reliability work. The budget turns reliability into a shared, quantitative trade-off instead of an argument.

## Burn rate

Burn rate is how fast the budget is being consumed relative to the rate that would exactly exhaust it at the end of the window. A burn rate of 1 uses the whole budget in 30 days; a burn rate of 14.4 uses 2 percent of a 30-day budget in one hour.

## Multiwindow, multi-burn-rate alerts

The Google SRE workbook recommends paging when the burn rate exceeds 14.4 over both a 1-hour and a 5-minute window, and also when it exceeds 6 over 6 hours and 30 minutes; a slower burn of 1 over three days opens a ticket instead. The long window gives significance, while the short window makes the alert reset quickly once the problem is fixed. This approach has better precision and recall than alerting on a raw error-rate threshold.
