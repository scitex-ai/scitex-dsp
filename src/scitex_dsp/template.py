#!./env/bin/python3
# -*- coding: utf-8 -*-


# FUnctions

if __name__ == "__main__":
    import sys

    import matplotlib.pyplot as plt
    import torch

    import scitex

    # Start
    CONFIG, sys.stdout, sys.stderr, plt, cc = scitex.session.start(sys, plt)

    # Close
    scitex.session.close(CONFIG)

    """
    """

    # EOF
