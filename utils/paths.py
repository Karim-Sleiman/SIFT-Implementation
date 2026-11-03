'''
utility functions for path specific logic
'''
from pathlib import Path

def get_name_from_path(raw_path):
    return Path(raw_path).stem
