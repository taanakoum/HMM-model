"""Lab self-tests. Run: python -m rca_analysis.tool_lab.selftest (or pytest rca_analysis/tool_lab/tests)."""


class Skip(Exception):
    pass


def require(module):
    try:
        return __import__(module)
    except ImportError as e:
        raise Skip(f"{module} not installed") from e
