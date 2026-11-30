"""The names the README tells users to import from ``proticelli.data`` are what the package exports.

Expected names are parsed from README.md, not taken from ``proticelli.data.__all__``, so a rename that updates
the code but not the docs (or the import line but not ``__all__``) fails here. No other test star-imports the
package, so a stale ``__all__`` entry (``from proticelli.data import *`` raising AttributeError) is otherwise
undetected.
"""

import re
import unittest
from pathlib import Path

README = Path(__file__).resolve().parents[1] / "README.md"


def documented_data_imports(text):
    """Every name in a ``from proticelli.data import ...`` statement of the README, single- or multi-line."""
    names = set()
    for match in re.finditer(r"from proticelli\.data import (\([^)]*\)|[^\n]*)", text):
        clause = re.sub(r"#[^\n]*", "", match.group(1)).strip("() \n")
        names.update(n.strip() for n in clause.replace("\n", " ").split(",") if n.strip())
    return names


class DocumentedExportsTests(unittest.TestCase):
    def test_readme_imports_resolve_explicitly_and_through_star_import(self):
        # Each README name must import by name and also come through `import *`, which uses `__all__`.
        self.assertTrue(README.is_file(), README)
        documented = documented_data_imports(README.read_text(encoding="utf-8"))
        self.assertTrue(documented, "no `from proticelli.data import` statement parsed from the README")

        import proticelli.data as data
        missing = sorted(n for n in documented if not hasattr(data, n))
        self.assertEqual(missing, [], "README names that proticelli.data does not define")

        namespace = {}
        exec("from proticelli.data import *", namespace)   # AttributeError here = stale name in __all__
        self.assertEqual(sorted(documented - namespace.keys()), [], "README names missing from __all__")


if __name__ == "__main__":
    unittest.main()
