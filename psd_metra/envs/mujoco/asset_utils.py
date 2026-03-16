import os


def asset_path(*parts):
    return os.path.join(os.path.dirname(__file__), "assets", *parts)
