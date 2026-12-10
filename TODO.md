# To do

## Fit window: balance between slope and fit error

`diff_calculator` now picks, among the windows allowed by `min_window`, `max_window` and
`max_error`, the window whose log-log MSD slope is closest to 1 (the diffusive regime). It does not
look at the fit error of the slope. A window with a slope close to 1 can still have a large fit
error (short or noisy window), and a slightly worse slope can come with a much smaller error.

Choose the window automatically with a balance between the two:

- how close the log-log slope is to 1 (best diffusive regime), and
- the fit error of the linear MSD fit (standard error of the slope, relative to the slope).

For example a score that combines both (weighted sum, or a ratio), or the Pareto front of the two
with a rule to pick one point on it. Keep the current choice available as an option for
comparison, and test the choice on long runs where the answer is known.
