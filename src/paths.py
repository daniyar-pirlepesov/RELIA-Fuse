"""Project root. Kept apart from data.py, which reads the MmCows cache when it is imported, so that scripts for the
other datasets run without MmCows."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
