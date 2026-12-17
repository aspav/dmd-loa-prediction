"""
generate_tables.py
Generates publication-ready Tables and Supplementary Material
from the DMD LoA prediction study results folders.

Usage:
    python generate_tables.py --results_dir /path/to/results --output_dir ./tables_output

All [INSERT] placeholders are written in RED BOLD in the output docx
so they are immediately visible.
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
import subprocess
import json
import re

# 