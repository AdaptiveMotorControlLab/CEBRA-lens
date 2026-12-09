# Custom metric template

Use this template to define a metric that takes captured layer activations.
Fill in the calculation in `_compute_per_layer()` and adapt `plot()` to the
result your metric returns.

```{literalinclude} ../../../demos/metric_template.py
:language: python
```
