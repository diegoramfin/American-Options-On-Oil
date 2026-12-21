# Model review checklist

Use this checklist when applying the models to a new data window.

1. **Contract terms.** Check each option's deliverable, exercise style and margin convention.
   The model treats WTI options as premium-paid and Brent options as futures-style margined.
   For USO and BNO, verify the trailing cash distributions and any splits.
2. **Contract coverage.** A current chain can omit contracts that expired or delisted after
   the valuation date. Check coverage near the money for each historical date.
3. **Quote timing.** Compare futures settlement times and ETF closing times. Investigate stale
   or asynchronous quotes when put-call bounds fail on the Validation sheet.
4. **Tree convergence.** Check the Tree sheet and increase the number of steps if the
   control-variate price is sensitive to the grid.
5. **Trading calendars.** Compare the calendar in `src/aoo/dates.py` with the exchange
   schedules for the dates you use. WTI uses the US equity calendar as an approximation.
6. **Numerical checks.** Compare model prices with the textbook cases at the precision
   printed in the source. Inspect LSM standard errors and tree agreement by expiry.
7. **Exercise dates.** LSM fits the exercise rule on separate paths from those used for
   pricing. The 50-date cap approximates longer American contracts with Bermudan exercise.
8. **Hedge design.** The backtest sells a near-ATM put, rebalances at the close each day
   and assumes zero trading costs. Check the effect of execution costs, the choice of
   volatility for the hedge and any remaining exposure to volatility changes.
