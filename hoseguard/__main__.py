"""python -m hoseguard <data_dir> <out.json> name=path:kind:date_column[:table] ... --vintage V --producer P"""
import sys

from .manifest import main

sys.exit(main())
