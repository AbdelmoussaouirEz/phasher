#!/usr/bin/env python3
"""
Convenience launcher — run phasher from inside the repo directory.

    python run.py

This avoids the 'cd ..' + 'python -m phasher' dance.
"""

import sys
import os

# add the parent directory so Python can find the 'phasher' package
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from phasher.__main__ import main

if __name__ == "__main__":
    main()
