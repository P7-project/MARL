# Typst Util

To run this utility:
+ [The data folder](./data/) is for the json data, it can hold multiple json files, but the json files need to follow the naming convention, `experiment_name.metric.json`. `experiment_name` and `metric` is used to find the correct files.
+ The script resolves `./data/` relative to the current working directory and imports [parser.py](./parser.py) from its own directory, so run it from [this folder](.) — that is, `src/marl/typst`, not the [root](../../../).
+ Then execute:
    ```console
    uv run master.py OUTPUT_FILE_NAME --experiments EXPERIMENT_NAME.. --metric METRIC
    ```
    Example with files `data/exp1.accuracy.json` and `data/exp2.accuracy.json`:
    ```console
    uv run master.py output --experiments exp1 exp2 --metric accuracy
    Created typst plot at: 'data/output.txt'
    ```

Use `--help` to see all the arguments:
```console
uv run master.py --help
```

## Arguments

### Positional arguments

- `output`
  - Base name for the generated Typst file.
  - The utility writes the result to `data/<output>.txt` in the working directory.
  - Do not include the `.txt` extension; it is added automatically.

### Required arguments

- `--experiments EXPERIMENT_NAME [EXPERIMENT_NAME ...]`
  - One or more experiment names to plot.
  - Each name selects `data/<experiment_name>.<metric>.json`.
  - Names are also used as the plot labels with the first letter capitalized.
  - If a selected file does not exist, that experiment is skipped.

- `--metric METRIC`
  - Metric used in the JSON filename and on the plot's y-axis.
  - For example, `--metric accuracy` selects files such as `exp1.accuracy.json`.
  - The y-axis label is the metric name with its first letter capitalized.

### Optional arguments

- `--resolution N`
  - Downsamples each series by keeping every `N`th data point, starting with the first point.
  - The default is `1`, which keeps all points.
  - Values of `1` or less disable downsampling.

- `--smooth N`
  - Applies a moving-average smoothing window of width `N` to each series.
  - The default is `1`, which disables smoothing.
  - At the ends of a series, the window is truncated to the available points.
  - Values of `1` or less disable smoothing.

- `--every N`
  - Places a plot marker every `N` x-axis steps.
  - The default is `None`, so no fixed marker interval is applied.

- `--xmin VALUE`
  - Sets the minimum x-axis limit.
  - The default is `None`, which lets Typst/Lilaq choose the lower limit automatically.

- `--xmax VALUE`
  - Sets the maximum x-axis limit.
  - The default is `None`, which lets Typst/Lilaq choose the upper limit automatically.

- `--ymin VALUE`
  - Sets the minimum y-axis limit.
  - The default is `None`, which lets Typst/Lilaq choose the lower limit automatically.

- `--ymax VALUE`
  - Sets the maximum y-axis limit.
  - The default is `None`, which lets Typst/Lilaq choose the upper limit automatically.

- `-h`, `--help`
  - Displays the command usage and argument descriptions, then exits.
