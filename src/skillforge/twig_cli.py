"""Console entry point. Keep non-editor installs of Skillforge dependency-free."""


def main():
    try:
        from .wsp_editor import main as run
    except ModuleNotFoundError as exc:
        if exc.name != 'numpy':
            raise
        raise SystemExit(
            'Twig requires NumPy. Run python -m pip install numpy==1.26.4 '
            'in your Python 3.11 or 3.12 environment.'
        ) from exc
    return run()
