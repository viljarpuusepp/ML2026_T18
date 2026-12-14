## Runtime and retained data

One sequential wall-clock run on this computer, using the full-fit models. Time includes reading each source CSV and required feature creation; model-loading time is separate. Truth v1 includes a temporary CSV write and reread. These are approximate implementation-specific timings, not a comparison of training costs. Retained counts are from held-out OOF decisions.

| Method | OOF records retained | Inference time, seconds | Model loading, seconds |
| --- | ---: | ---: | ---: |
$runtime_rows
