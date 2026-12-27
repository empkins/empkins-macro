import importlib

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "empkins_macro.feature_extraction",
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


def test_type_helpers_used_by_the_analysis_repositories():
    from empkins_macro.utils._types import path_t, str_t

    assert path_t.__constraints__
    assert str_t.__constraints__
