def test_environment_is_python_313():
    import sys

    assert sys.version_info[:2] == (3, 13)


def test_core_dependencies_import():
    import fastapi
    import httpx
    import pydantic

    assert fastapi and httpx and pydantic
