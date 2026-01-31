from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext as _build_ext


def _numpy_include():
    import numpy

    return numpy.get_include()


extensions = [
    Extension(
        "lut_cython",
        ["lut_cython.pyx"],
        include_dirs=[_numpy_include()],
    )
]

try:
    from Cython.Build import cythonize

    ext_modules = cythonize(extensions, language_level=3)
except Exception:
    # Fallback for environments without Cython; expects generated C file.
    ext_modules = [
        Extension(
            "lut_cython",
            ["lut_cython.c"],
            include_dirs=[_numpy_include()],
        )
    ]


class build_ext(_build_ext):
    def finalize_options(self):
        super().finalize_options()
        # Ensure numpy is available for include path resolution
        import numpy

        self.include_dirs.append(numpy.get_include())


setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)
