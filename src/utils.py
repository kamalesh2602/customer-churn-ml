import os

def get_project_root():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

def get_path_from_root(*paths):
    return os.path.join(get_project_root(), *paths)