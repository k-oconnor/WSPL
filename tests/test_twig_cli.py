"""Smoke tests for the installed console script's entry point."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tomllib
import unittest
from unittest.mock import patch

from skillforge import __version__, twig_cli


class TwigCliTests(unittest.TestCase):
    def test_version_matches_distribution(self):
        with (Path(__file__).resolve().parents[1] / 'pyproject.toml').open('rb') as f:
            project = tomllib.load(f)['project']
        self.assertEqual(project['version'], __version__)
        self.assertEqual(project['scripts']['twig'], 'skillforge.twig_cli:main')
        output = io.StringIO()
        with patch.object(sys, 'argv', ['twig', '--version']), redirect_stdout(output):
            with self.assertRaises(SystemExit) as exit_status:
                twig_cli.main()
        self.assertEqual(exit_status.exception.code, 0)
        self.assertEqual(output.getvalue().strip(), f'Twig {__version__}')
