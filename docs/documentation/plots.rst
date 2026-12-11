Plots
=====

pythermalcomfort can draw the charts most used in thermal comfort and heat stress
work, such as comfort zones, adaptive comfort charts and psychrometric charts.
You choose a model, the two inputs to put on the axes and the values of the other
inputs. pythermalcomfort then runs the model and draws the chart with Matplotlib.

Install
-------

The charts need Matplotlib, which pythermalcomfort does not install by default.
Install it together with pythermalcomfort with:

.. code-block:: bash

    pip install "pythermalcomfort[plots]"

A first chart
-------------

This chart shows which combinations of air temperature and relative humidity are
comfortable for a person doing office work, according to the PMV model.

.. plot::
    :include-source:

    from pythermalcomfort.models import pmv_ppd_iso
    from pythermalcomfort.plots.matplotlib import ThresholdPlot

    result = (
        ThresholdPlot(model_func=pmv_ppd_iso)
        .set_x_axis(name="tdb", min_val=18, max_val=34)
        .set_y_axis(name="rh", min_val=20, max_val=100)
        .set_params(vr=0.1, met=1.2, clo=0.5)
        .set_regions(output="pmv", thresholds=[-0.5, 0.5])
        .plot(title="PMV comfort zone for office work")
    )
    result.ax.set_xlabel("Air temperature [°C]")
    result.ax.set_ylabel("Relative humidity [%]")

Grey areas are outside the range where the model can be applied.

Each chart type is a Python class, here ``ThresholdPlot``.
You create it with a model, describe the chart with the ``set_...`` methods and
then call ``plot()``.
``plot()`` returns the Matplotlib figure and axes, so you can add your own data,
labels or notes with normal Matplotlib code, as the last two lines do.

Chart types
-----------

- :doc:`Comfort zone chart <plots/matplotlib/threshold_plot>` (``ThresholdPlot``)
  shows which combinations of two inputs, such as air temperature and humidity,
  are comfortable or stressful.
- :doc:`Time in each category <plots/matplotlib/summary_plot>` (``SummaryPlot``)
  shows what share of your measured or simulated hours falls in each comfort or
  heat stress category.
- :doc:`Psychrometric chart <plots/matplotlib/psychrometric_plot>`
  (``PsychrometricPlot``) draws a comfort zone on a psychrometric chart.
- :doc:`Adaptive comfort chart <plots/matplotlib/adaptive_plot>` (``AdaptivePlot``)
  draws the ASHRAE 55 or EN 16798 comfort bands against outdoor temperature.

Each link opens a page with worked examples for that chart.

Examples from thermal comfort and heat stress research
------------------------------------------------------

:doc:`These examples <plots/matplotlib/example_plots>` combine the charts with each
other and with your own data.
For example, they put a comfort zone next to the time spent in each zone, or show a
year of hourly comfort data as a heatmap.

Changing the style
------------------

The charts use a few style settings of their own: the Arial font where it is
installed, bold titles, grey axes, and no frame lines on the top and right.
These settings apply only to pythermalcomfort charts.
Any Matplotlib settings you make yourself take priority, for example with
``plt.rcParams``, ``plt.style.use``, a seaborn theme or a ``matplotlibrc`` file.

To change one of the settings, edit ``plot_style``.
For example, this turns bold titles off:

.. code-block:: python

    from pythermalcomfort.plots.matplotlib import plot_style

    plot_style["axes.titleweight"] = "normal"  # or plot_style.clear() for plain Matplotlib

The settings apply only while ``plot()`` runs, so a legend, title or text you add
afterwards uses plain Matplotlib styling.
To keep the pythermalcomfort style for those too, put the chart and your additions
inside ``plot_style_context()``:

.. code-block:: python

    from pythermalcomfort.models import adaptive_ashrae
    from pythermalcomfort.plots.matplotlib import AdaptivePlot, plot_style_context

    with plot_style_context():
        result = AdaptivePlot(model_func=adaptive_ashrae).plot(title="ASHRAE 55")
        result.ax.scatter([25], [29], label="Measured")
        result.ax.legend()

Full reference
--------------

The :doc:`plots_reference` page lists every chart class with all its methods and
parameters.

Limitations
-----------

The charts are drawn with Matplotlib only.
We plan to support other plotting libraries, such as Plotly, in the future.

.. toctree::
    :hidden:

    plots/matplotlib/threshold_plot.ipynb
    plots/matplotlib/summary_plot.ipynb
    plots/matplotlib/psychrometric_plot.ipynb
    plots/matplotlib/adaptive_plot.ipynb
    plots/matplotlib/example_plots.ipynb
    plots_reference
