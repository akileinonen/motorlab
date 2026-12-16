"""CLI:  python -m motorlab.drive design.json [config.json | key=value ...]  -> JSON on stdout."""
import json
import sys

from .api import simulate


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        print(simulate.__module__ and __import__("motorlab.drive.api", fromlist=["x"]).__doc__)
        return 0
    cfg: dict = {}
    for a in argv[1:]:
        if "=" in a:
            k, v = a.split("=", 1)
            try:
                v = json.loads(v)
            except json.JSONDecodeError:
                pass
            cur = cfg
            parts = k.split(".")
            for part in parts[:-1]:
                cur = cur.setdefault(part, {})
            cur[parts[-1]] = v
        else:
            with open(a) as fh:
                cfg.update(json.load(fh))
    json.dump(simulate(argv[0], cfg), sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
