import importlib

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "empkins_macro.feature_extraction",
        "empkins_macro.feature_extraction.generic",
        "empkins_macro.feature_extraction.body_posture_expert",
        "empkins_macro.feature_extraction.postural_sway",
    ],
)
def test_core_imports(module):
    importlib.import_module(module)


def test_import_all_modules():
    import pkgutil

    import empkins_macro

    for module in pkgutil.walk_packages(empkins_macro.__path__, "empkins_macro."):
        importlib.import_module(module.name)
