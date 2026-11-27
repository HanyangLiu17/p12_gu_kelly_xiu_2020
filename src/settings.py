"""Resolve course paths and credentials, and define the committed research dates.

Command-line overrides use --NAME=value or --NAME value. Local environment
settings may change machine paths and credentials. Dates travel with the code.
"""

import sys
from datetime import datetime
from pathlib import Path
from platform import system

from decouple import config as _config


def find_all_caps_cli_vars(argv=sys.argv):
    """Read uppercase command-line options in either accepted form."""
    result = {}
    i = 0
    while i < len(argv):
        arg = argv[i]
        # Handle --VAR=value format
        if arg.startswith("--") and "=" in arg and arg[2:].split("=")[0].isupper():
            var_name, value = arg[2:].split("=", 1)
            result[var_name] = value
        # Handle --VAR value format (where value is the next argument)
        elif arg.startswith("--") and arg[2:].isupper() and i + 1 < len(argv):
            var_name = arg[2:]
            value = argv[i + 1]
            # Only use this value if it doesn't look like another option
            if not value.startswith("--"):
                result[var_name] = value
                i += 1  # Skip the next argument since we used it as a value
        i += 1
    return result


cli_vars = find_all_caps_cli_vars()

defaults = {}

# Absolute path to root directory of the project
if "BASE_DIR" in cli_vars:
    defaults["BASE_DIR"] = Path(cli_vars["BASE_DIR"])
else:
    defaults["BASE_DIR"] = Path(__file__).absolute().parent.parent


# OS type
def get_os():
    return {"Windows": "windows", "Darwin": "nix", "Linux": "nix"}.get(system(), "unknown")


defaults["OS_TYPE"] = cli_vars.get("OS_TYPE", get_os())


## Stata executable
def get_stata_exe():
    """Get the name of the Stata executable based on the OS type."""
    if defaults["OS_TYPE"] == "windows":
        return "StataMP-64.exe"
    elif defaults["OS_TYPE"] == "nix":
        return "stata-mp"
    else:
        raise ValueError("Unknown OS type")


if "STATA_EXE" in cli_vars:
    defaults["STATA_EXE"] = cli_vars["STATA_EXE"]
else:
    defaults["STATA_EXE"] = get_stata_exe()

## Dates
START_DATE = datetime.strptime("1957-03-01", "%Y-%m-%d")
END_DATE = datetime.strptime("2016-12-31", "%Y-%m-%d")


# Change END_DATE in Git after confirming coverage of every source for the update.
FIRST_OOS_YEAR = 1987
ORIGINAL_END_YEAR = 2016
COST_GRID_BPS = (0, 5, 10, 25, 50)
defaults.update(START_DATE=START_DATE, END_DATE=END_DATE, WRDS_USERNAME="jiaruifeng")

## File paths
def if_relative_make_abs(path):
    """Resolve relative configuration paths against BASE_DIR."""
    return (defaults["BASE_DIR"] / Path(path)).resolve()


defaults = {
    "DATA_DIR": if_relative_make_abs(Path("_data")),
    "MANUAL_DATA_DIR": if_relative_make_abs(Path("data_manual")),
    "OUTPUT_DIR": if_relative_make_abs(Path("_output")),
    **defaults,
}


def config(
    var_name,
    default=None,
    cast=None,
    settings_py_defaults=defaults,
    cli_vars=cli_vars,
    convert_dir_vars_to_abs_path=True,
):
    """Config defines a variable that can be used in the project. The definition of variables follows
    an order of precedence:
    1. Command line arguments
    2. Environment variables
    3. Settings.py file
    4. Defaults defined in-line in the local file
    5. Error
    """

    # Analysis dates are committed and cannot be overridden by local environments.
    if var_name in {"START_DATE", "END_DATE"}:
        value = settings_py_defaults[var_name]
        return cast(value) if cast is not None else value

    missing = object()
    value = cli_vars.get(var_name)
    if value is None:
        value = _config(var_name, default=missing)
    if value is not missing:
        value = cast(value) if cast is not None else value
        if "DIR" in var_name and convert_dir_vars_to_abs_path:
            value = if_relative_make_abs(value)
        return value

    if var_name in defaults:
        value = defaults[var_name]
        return cast(value) if cast is not None else value

    # Preserve decouple's casting and error handling for a caller-provided default.
    try:
        return _config(var_name, default=default, cast=cast)
    except Exception as e:
        raise ValueError(
            f"Configuration variable '{var_name}' is not defined. "
            f"Please set it via:\n"
            f"  1. Command line: --{var_name}=value\n"
            f"  2. Environment variable: export {var_name}=value\n"
            f"  3. .env file: {var_name}=value\n"
            f"Original error: {e}"
        ) from e


def run_dirs(root=None):
    """Resolve the independent data/output locations, or one isolated experiment."""
    if root is None:
        return config("DATA_DIR"), config("OUTPUT_DIR")
    parent = Path(root).expanduser().resolve()
    return parent / "_data", parent / "_output"


def create_directories():
    config("DATA_DIR").mkdir(parents=True, exist_ok=True)
    config("OUTPUT_DIR").mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    create_directories()
