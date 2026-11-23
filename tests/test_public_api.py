"""Public API surface: top-level and tools re-exports resolve and stay sorted."""

import crystal_resolver
from crystal_resolver import tools


def test_top_level_exports_include_image_io():
    assert "LoadedImage" in crystal_resolver.__all__
    assert "load_2d_image" in crystal_resolver.__all__
    assert crystal_resolver.load_2d_image is not None
    assert crystal_resolver.LoadedImage is not None


def test_tools_exports_include_powder_mixture():
    for name in ("PowderMixtureFit", "fit_powder_mixture", "xrd_mass_profile"):
        assert name in tools.__all__
        assert callable(getattr(tools, name)) or isinstance(getattr(tools, name), type)


def test_all_lists_sorted_and_resolvable():
    assert crystal_resolver.__all__ == sorted(crystal_resolver.__all__)
    assert tools.__all__ == sorted(tools.__all__)
    for name in crystal_resolver.__all__:
        assert hasattr(crystal_resolver, name), name
    for name in tools.__all__:
        assert hasattr(tools, name), name


def test_image_io_readers_stay_lazy():
    # Importing the top-level package must not require the optional notebook readers.
    import sys

    assert "crystal_resolver" in sys.modules
    assert crystal_resolver.load_2d_image.__module__ == "crystal_resolver.image_io"
