"""
.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from pde.tools.parse_duration import parse_duration


def test_parse_duration():
    """Test function signature checks."""

    def p(value):
        return parse_duration(value).total_seconds()

    assert p("0") == 0
    assert p("1") == 1
    assert p("1:2") == 62
    assert p("1:2:3") == 3723
    assert p("-P1D") == -86400
    assert p("-P1DT2H") == -93600
    assert p("P1DT2H") == 93600
    assert p("1 day -02:00:00") == 79200
