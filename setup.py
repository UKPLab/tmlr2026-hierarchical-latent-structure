"""Python setup.py for tmlr2026_hierarchical_latent_structure package"""
import io
import os
from setuptools import find_packages, setup


def read(*paths, **kwargs):
    """Read the contents of a text file safely.
    >>> read("tmlr2026_hierarchical_latent_structure", "VERSION")
    '0.1.0'
    >>> read("README.md")
    ...
    """

    content = ""
    with io.open(
        os.path.join(os.path.dirname(__file__), *paths),
        encoding=kwargs.get("encoding", "utf8"),
    ) as open_file:
        content = open_file.read().strip()
    return content


def read_requirements(path):
    return [
        line.strip()
        for line in read(path).split("\n")
        if not line.startswith(('"', "#", "-", "git+"))
    ]


setup(
    name="tmlr2026_hierarchical_latent_structure",
    url="https://github.com/UKPLab/tmlr2026-hierarchical-latent-structure/",
    long_description=read("README.md"),
    long_description_content_type="text/markdown",
    author="author_name",
    packages=find_packages(exclude=["tests", ".github"]),
    install_requires=read_requirements("requirements.txt"),
    entry_points={
        "console_scripts": ["tmlr2026_hierarchical_latent_structure = tmlr2026_hierarchical_latent_structure.__main__:main"]
    },
    extras_require={"test": read_requirements("requirements-dev.txt")},
)
