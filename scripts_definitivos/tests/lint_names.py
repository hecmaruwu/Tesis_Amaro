"""Chequeo AST mínimo (sin pyflakes): nombres usados que nunca se definen/importan en el módulo ni son builtins."""
import ast, builtins, sys


def undefined_names(path):
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    defined = set(dir(builtins)) | {"__file__", "__name__", "__doc__"}
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(n.name)
            if not isinstance(n, ast.ClassDef):
                a = n.args
                for x in a.posonlyargs + a.args + a.kwonlyargs:
                    defined.add(x.arg)
                if a.vararg: defined.add(a.vararg.arg)
                if a.kwarg: defined.add(a.kwarg.arg)
        elif isinstance(n, ast.Lambda):
            for x in n.args.args + n.args.kwonlyargs: defined.add(x.arg)
            if n.args.vararg: defined.add(n.args.vararg.arg)
            if n.args.kwarg: defined.add(n.args.kwarg.arg)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for al in n.names:
                defined.add((al.asname or al.name).split(".")[0])
        elif isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            defined.add(n.id)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            defined.add(n.name)
        elif isinstance(n, ast.arg):
            defined.add(n.arg)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            defined.update(n.names)
    bad = sorted({(n.id, n.lineno) for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in defined})
    return bad


if __name__ == "__main__":
    rc = 0
    for p in sys.argv[1:]:
        b = undefined_names(p)
        print(p, "OK" if not b else b)
        rc |= bool(b)
    sys.exit(rc)
