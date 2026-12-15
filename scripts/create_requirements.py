#!/usr/bin/env python3
"""This script creates the requirements files in the project."""

from __future__ import annotations

import csv
import subprocess as sp
from dataclasses import dataclass, field
from pathlib import Path
from string import Template

PACKAGE_PATH = Path(__file__).resolve().parents[1]
MIN_PYTHON_VERSION = "3.12"
MAX_PYTHON_VERSION = "3.15"


@dataclass
class Requirement:
    """Simple class collecting data for a single python package."""

    name: str  # name of the python package
    version_min: str  # minimal version
    usage: str = ""  # description for how the package is used in py-pde
    relation: str | None = None  # relation used to compare version number
    groups: set[str] = field(default_factory=set)  # define requirement groups
    extra_requirements: str = ""  # additional requirements, e.g., on platform

    @property
    def short_version(self) -> str:
        """str: simplified version_min string"""
        version = self.version_min.split(",")[0]  # only use the first part
        processing = True
        while processing:
            if version.endswith(".0"):
                version = version[:-2]
            else:
                processing = False
        return version

    def line(self, relation: str = ">=") -> str:
        """Create a line for a requirements file.

        Args:
            relation (str):
                The relation used for version_min comparison if self.relation is None

        Returns:
            str: A string that can be written to a requirements file
        """
        if self.relation is not None:
            relation = self.relation
        if self.extra_requirements:
            return f"{self.name}{relation}{self.version_min}; {self.extra_requirements}"
        return f"{self.name}{relation}{self.version_min}"


REQUIREMENTS = [
    # essential requirements
    Requirement(
        name="matplotlib",
        version_min="3.1",
        usage="Visualizing results",
        groups={"essential"},
    ),
    Requirement(
        name="numba",
        version_min="0.59",
        usage="Just-in-time compilation to accelerate numerics",
        groups={"essential"},
    ),
    Requirement(
        name="numpy",
        version_min="2.0",
        usage="Handling numerical data",
        groups={"essential"},
    ),
    Requirement(
        name="scipy",
        version_min="1.10",
        usage="Miscellaneous scientific functions",
        groups={"essential"},
    ),
    Requirement(
        name="sympy",
        version_min="1.9",
        usage="Dealing with user-defined mathematical expressions",
        groups={"essential"},
    ),
    Requirement(
        name="tqdm",
        version_min="4.66",
        usage="Display progress bars during calculations",
        groups={"essential"},
    ),
    # general, optional requirements
    Requirement(
        name="av",
        version_min="12.0",
        usage="Reading and writing videos",
        groups={"full", "docs"},
    ),
    Requirement(
        name="h5py",
        version_min="2.10",
        usage="Storing data in the hierarchical file format",
        groups={"full", "multiprocessing", "docs"},
    ),
    Requirement(
        name="py-modelrunner",
        version_min="0.20.2",
        usage="Running simulations and handling I/O",
        groups={"full", "docs"},
    ),
    Requirement(
        name="pandas",
        version_min="2",
        usage="Handling tabular data",
        groups={"full", "multiprocessing", "docs"},
    ),
    Requirement(
        name="pyfftw",
        version_min="0.12",
        usage="Faster Fourier transforms",
        groups=set(),
        # TODO: include in "full" group when pyfftw supports python 3.12
    ),
    Requirement(
        name="rocket-fft",
        version_min="0.2.4",
        usage="Numba-compiled fast Fourier transforms",
        groups={"full"},
    ),
    Requirement(
        name="jax",
        version_min="0.7",
        usage="Using `jax` as a backend",
        groups={"full", "docs"},
    ),
    Requirement(
        name="torch",
        version_min="2.9",
        usage="Using `torch` as a backend",
        groups={"full", "docs"},
    ),
    Requirement(
        name="mlx",
        version_min="0.32",
        usage="Using `mlx` as a backend",
        groups={"full", "docs"},
        extra_requirements="sys_platform == 'darwin' and platform_machine == 'arm64'",
    ),
    Requirement(
        name="ipython",
        version_min="8",
        usage="Interactive python sessions",
        groups={"full", "interactive"},
    ),
    Requirement(
        name="ipywidgets",
        version_min="8",
        usage="Jupyter notebook support",
        groups={"full", "interactive"},
    ),
    Requirement(
        name="mpi4py",
        version_min="3",
        usage="Parallel processing using MPI",
        groups={"multiprocessing", "docs"},
    ),
    Requirement(
        name="napari",
        version_min="0.4.8",
        usage="Displaying images interactively",
        groups={"interactive"},
    ),
    Requirement(
        name="numba-mpi",
        version_min="0.22",
        usage="Parallel processing using MPI+numba",
        groups={"multiprocessing", "docs"},
    ),
    # mostly for documentation
    Requirement(name="Sphinx", version_min="4", groups={"docs"}),
    Requirement(name="sphinx-autodoc-annotation", version_min="1.0", groups={"docs"}),
    Requirement(name="sphinx-gallery", version_min="0.6", groups={"docs"}),
    Requirement(name="sphinx-rtd-theme", version_min="1", groups={"docs"}),
    Requirement(name="pydot", version_min="3", groups={"docs"}),
    Requirement(name="Pillow", version_min="7.0", groups={"docs"}),
    Requirement(name="utilitiez", version_min="0.3", groups={"docs", "tests"}),
    # mostly for scripts
    Requirement(name="docformatter", version_min="1.7", groups={"scripts"}),
    Requirement(name="pre-commit", version_min="3", groups={"scripts"}),
    Requirement(name="ruff", version_min="0.6", groups={"scripts"}),
    Requirement(name="mypy", version_min="1.8", groups={"scripts", "tests"}),
    # mostly for testing
    Requirement(
        name="jupyter_contrib_nbextensions", version_min="0.5", groups={"tests"}
    ),
    Requirement(name="notebook", version_min="7", groups={"tests"}),
    Requirement(name="pytest", version_min="5.4", groups={"tests"}),
    Requirement(name="pytest-cov", version_min="2.8", groups={"tests"}),
    Requirement(name="pytest-xdist", version_min="1.30", groups={"tests"}),
]


SETUP_WARNING = (
    "# THIS FILE IS CREATED AUTOMATICALLY AND ALL MANUAL CHANGES WILL BE OVERWRITTEN\n"
    "# If you want to adjust settings in this file, change scripts/_templates/{}\n\n"
)


def write_requirements_txt(
    path: Path,
    requirements: list[Requirement],
    *,
    relation: str = ">=",
    ref_base: bool = False,
    comment: str | None = None,
):
    """Write requirements to a requirements.txt file.

    Args:
        path (:class:`Path`): The path where the requirements are written
        requirements (list): The requirements to be written
        relation (str): The relation that is used in the requirements file
        ref_base (bool): Whether the basic requirements.txt is referenced
        comment (str): An optional comment on top of the requirements file
    """
    print(f"Write `{path}`")
    path.parent.mkdir(exist_ok=True, parents=True)  # ensure path exists
    with path.open("w") as fp:
        if comment:
            fp.write(f"# {comment}\n")
        if ref_base:
            levels = len(path.parent.relative_to(PACKAGE_PATH).parts)
            reference_path = Path("/".join([".."] * levels)) / "requirements.txt"
            fp.write(f"-r {reference_path}\n")
        for reference in sorted(requirements, key=lambda r: r.name.lower()):
            fp.write(reference.line(relation) + "\n")


def write_requirements_csv(
    path: Path, requirements: list[Requirement], *, incl_version: bool = True
):
    """Write requirements to a CSV file.

    Args:
        path (:class:`Path`): The path where the requirements are written
        requirements (list): The requirements to be written
    """
    print(f"Write `{path}`")
    with path.open("w") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        if incl_version:
            writer.writerow(["Package", "Minimal version", "Usage"])
        else:
            writer.writerow(["Package", "Usage"])
        for r in sorted(requirements, key=lambda r: r.name.lower()):
            if incl_version:
                writer.writerow([r.name, r.short_version, r.usage])
            else:
                writer.writerow([r.name, r.usage])


def write_requirements_py(path: Path, requirements: list[Requirement]):
    """Write requirements check into a python module.

    Args:
        path (:class:`Path`): The path where the requirements are written
        requirements (list): The requirements to be written
    """
    print(f"Modify `{path}`")

    # read user-created content of file
    content = []
    with path.open() as fp:
        for line in fp:
            if "GENERATED CODE" in line:
                content.append(line)
                break
            content.append(line)
        else:
            msg = "Could not find the token 'GENERATED CODE'"
            raise ValueError(msg)

    # add generated code
    content.extend(
        f'check_package_version("{r.name}", "{r.version_min}")\n'
        for r in sorted(requirements, key=lambda r: r.name.lower())
    )
    content.append("del check_package_version\n")

    # write content back to file
    with path.open("w") as fp:
        fp.writelines(content)


def write_from_template(
    path: Path,
    template_name: str,
    *,
    requirements: list[Requirement] | None = None,
    fix_format: bool = False,
    add_warning: bool = True,
):
    """Write file based on a template.

    Args:
        path (:class:`Path`): The path where the requirements are written
        template_name (str): The name of the template
        requirements (list): The requirements to be written
        fix_format (bool): If True, script will be formatted using `ruff`
        add_warning (bool): If True, adds a warning that file is generated
    """
    print(f"Write `{path}`")

    # load template data
    template_path = Path(__file__).parent / "_templates" / template_name
    with template_path.open("r") as fp:
        template = Template(fp.read())

    # parse python version_min
    major, minor = MAX_PYTHON_VERSION.split(".")
    minor_next = int(minor) + 1

    # determine template substitutes
    substitutes = {
        "MIN_PYTHON_VERSION": MIN_PYTHON_VERSION,
        "MIN_PYTHON_VERSION_NODOT": MIN_PYTHON_VERSION.replace(".", ""),
        "MAX_PYTHON_VERSION": MAX_PYTHON_VERSION,
        "MAX_PYTHON_VERSION_NEXT": f"{major}.{minor_next}",
    }
    if requirements:
        req_list = (
            "[" + ", ".join('"' + ref.line(">=") + '"' for ref in requirements) + "]"
        )
        substitutes["INSTALL_REQUIRES"] = req_list
    for ref in REQUIREMENTS:
        substitutes[ref.name.replace("-", "_")] = ref.line(">=")
    content = template.substitute(substitutes)

    # write content to file
    with path.open("w") as fp:
        if add_warning:
            fp.writelines(SETUP_WARNING.format(template_name))
        fp.writelines(content)

    # call ruff formatter on it
    if fix_format:
        sp.check_call(["ruff", "--config", "../pyproject.toml", str(path)])


def main():
    """Main function creating all the requirements."""
    root = Path(PACKAGE_PATH)

    # write basic requirements
    write_requirements_txt(
        root / "requirements.txt",
        [r for r in REQUIREMENTS if "essential" in r.groups],
    )
    # write basic requirements
    write_requirements_txt(
        root / "pde" / "tools" / "resources" / "requirements_basic.txt",
        [r for r in REQUIREMENTS if "essential" in r.groups],
        comment="These are the basic requirements for the package",
    )

    # write minimal requirements to tests folder
    write_requirements_txt(
        root / "tests" / "requirements_min.txt",
        [r for r in REQUIREMENTS if "essential" in r.groups],
        relation="~=",
        comment="These are the minimal requirements used to test compatibility",
    )

    # write full requirements to tests folder
    write_requirements_txt(
        root / "tests" / "requirements_full.txt",
        [r for r in REQUIREMENTS if "essential" in r.groups or "full" in r.groups],
        comment="These are the full requirements used to test all functions",
    )

    # write full requirements to tests folder
    write_requirements_txt(
        root / "pde" / "tools" / "resources" / "requirements_full.txt",
        [r for r in REQUIREMENTS if "essential" in r.groups or "full" in r.groups],
        comment="These are the full requirements used to test all functions",
    )

    # write full requirements to tests folder
    write_requirements_txt(
        root / "tests" / "requirements_mpi.txt",
        [
            r
            for r in REQUIREMENTS
            if "essential" in r.groups or "multiprocessing" in r.groups
        ],
        comment="These are requirements used to test multiprocessing",
    )
    write_requirements_txt(
        root / "pde" / "tools" / "resources" / "requirements_mpi.txt",
        [
            r
            for r in REQUIREMENTS
            if "essential" in r.groups or "multiprocessing" in r.groups
        ],
        comment="These are requirements for supporting multiprocessing",
    )

    # write requirements to tests folder
    write_requirements_txt(
        root / "scripts" / "requirements.txt",
        [r for r in REQUIREMENTS if "scripts" in r.groups],
        ref_base=True,
    )
    # write requirements to tests folder
    write_requirements_txt(
        root / "tests" / "requirements.txt",
        [r for r in REQUIREMENTS if "tests" in r.groups],
        ref_base=True,
    )

    # write requirements to docs folder
    write_requirements_txt(
        root / "docs" / "requirements.txt",
        [r for r in REQUIREMENTS if "docs" in r.groups],
        ref_base=True,
    )

    # write requirements for documentation as CSV
    write_requirements_csv(
        root / "docs" / "source" / "_static" / "requirements_main.csv",
        [r for r in REQUIREMENTS if "essential" in r.groups],
    )

    # write requirements for documentation as CSV
    write_requirements_csv(
        root / "docs" / "source" / "_static" / "requirements_optional.csv",
        [
            r
            for r in REQUIREMENTS
            if any(
                group in r.groups
                for group in ["full", "interactive", "multiprocessing"]
            )
            and "essential" not in r.groups
        ],
    )

    # write pyproject.toml
    write_from_template(
        root / "pyproject.toml",
        "_pyproject.toml",
        requirements=[r for r in REQUIREMENTS if "essential" in r.groups],
    )

    # write pyproject.toml
    write_from_template(root / "runtime.txt", "_runtime.txt", add_warning=False)


if __name__ == "__main__":
    main()
