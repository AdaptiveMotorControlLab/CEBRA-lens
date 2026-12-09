# Build the book locally

Activate the Python 3.12 environment from the
[installation guide](docs/installation.md). Run these commands from the
repository root, where `_config.yml` and `_toc.yml` live.

```bash
python -m pip install -e . -r docs/requirements.txt
jupyter-book build .
```

Open `_build/html/index.html` in your browser. Use
`xdg-open _build/html/index.html` on Linux or `open _build/html/index.html`
on macOS. To rebuild from scratch, run `jupyter-book clean .` before building.
The book renders the saved notebooks without executing their training cells.

## Hosting the book

Please see the [Jupyter Book documentation](https://jupyterbook.org/publish/web.html) to discover options for deploying a book online using services such as GitHub, GitLab, or Netlify.

For GitHub and GitLab deployment specifically, the [cookiecutter-jupyter-book](https://github.com/executablebooks/cookiecutter-jupyter-book) includes templates for, and information about, optional continuous integration (CI) workflow files to help easily and automatically deploy books online with GitHub or GitLab. For example, if you chose `github` for the `include_ci` cookiecutter option, your book template was created with a GitHub actions workflow file that, once pushed to GitHub, automatically renders and pushes your book to the `gh-pages` branch of your repo and hosts it on GitHub Pages when a push or pull request is made to the main branch.

## Contributors

We welcome and recognize all contributions. You can see a list of current contributors in the [contributors tab](https://github.com/eloisehabek/cebra_lens_jupyter_book/graphs/contributors).

## Credits

This project is created using the excellent open source [Jupyter Book project](https://jupyterbook.org/) and the [executablebooks/cookiecutter-jupyter-book template](https://github.com/executablebooks/cookiecutter-jupyter-book).
