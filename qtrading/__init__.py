"""
qtrading - quantitative trading research framework.

A from-scratch quant research framework that designs, validates, and combines
systematic trading strategies under a strict anti-overfitting discipline.

Public entry points (installed as console scripts via ``pip install -e .``):

    qtrading-gate        run the universal signal gate self-test
    qtrading-live        generate the current monthly equity picks
    qtrading-barbell     run the core + aggressive-sleeve frontier
    qtrading-combine     inverse-volatility combination of books

Modules are flat in this package because they import each other by name. Use::

    from qtrading import config, fnspid, gate
    import qtrading.combine_engine as ce

See the project README for the book stack and validation methodology.
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
