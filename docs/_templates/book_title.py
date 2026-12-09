"""Load the book's HTML title template alongside the theme templates."""

from pathlib import Path


def add_title_template(app, config):
    config.templates_path.insert(0, str(Path(__file__).parent))


def setup(app):
    app.connect("config-inited", add_title_template)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
