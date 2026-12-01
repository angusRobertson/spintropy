"""
Finds the literature references behind a script
without running it. It reads the script, works out which functions
of the package the script uses, reads the citation attribute that
add_citation() gave each of them, follows the functions that those
functions use in turn, and files what it finds in Citations().

Syntax:

    name = citation_helper(source)
    name = citation_helper(source, level)

Parameters:

    source  - the path of a Python file, as a character string or
              a path object; or a function or a class, whose own
              references are then collected

    level   - optional, a positive integer: how far down the tree
              of calls to look. Level 1 is the functions that the
              file itself names; level 2, the default, adds the
              functions that those functions name; and so on.
              None follows the tree to its end, so that every
              building block behind the script is represented

Outputs:

    name    - character string, the name under which the references
              are filed in Citations(): the absolute path of the
              file, or the qualified name of the function or class

Note: there is no citation_helper.m in Spinach.

Note: the file is parsed, never executed, so the references of a
      simulation that takes hours are found in a moment. The only
      code that runs is the import of the modules that define the
      functions found, as the script itself would import them. A
      name that cannot be imported, for want of an optional
      dependency for instance, is reported in one warning and its
      references are left out.

Note: a name counts as used when the file refers to it, not when it
      merely imports it. That is what makes

          from spintropy import *

      cost nothing: of the several hundred names it brings in, only
      those the file goes on to use are looked at. A local variable
      that shares the name of a function of the package does not
      count as a use of the function, wherever it is read from. A
      name that one scope both imports and assigns is taken to be
      the import.

Note: an add_citation decorator that the file puts on one of its own
      functions or classes is read from the text of the file, at
      level 1, so a script can state its own references. Its two
      arguments have to be written out as character strings; a
      decorator whose arguments are computed is reported in the
      warning.

Note: the tree is followed statically, module by module: a function
      is taken to use every function of the package that the module
      defining it refers to. A function that chooses among several
      others when it runs is therefore credited with all of them.
      The level argument limits how far this goes.

Note: a class has the references of its own decorators only, not
      those of a class it inherits from. Under a star import, a name
      that the file binds itself is the file's own. The modules that
      a script imports from outside the package are not read, and a
      module of the package that cannot be read is reported in the
      warning.

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import ast
import collections
import importlib
import inspect
import os
import sys
import types
import warnings

from spintropy import Citations


def citation_helper(source: object, level: int | None = 2) -> str:
    """File the references behind a script, a function or a class in Citations(), and return the name they are under."""

    # Check consistency
    _grumble(source, level)

    # The record to file into, and the state of the walk over the tree of calls
    record = Citations()
    package = __name__.split('.')[0]
    failures: list[str] = []
    pending: collections.deque[tuple[str, int]] = collections.deque()
    scanned: set[str] = set()
    reached: set[int] = set()

    if isinstance(source, (str, os.PathLike)):
        # A file: it is the root of the tree, and what it names is level 1
        name = os.path.abspath(os.fspath(source))
        record.clear(name)
        pending.append((name, 0))
    else:
        # A function or a class: its own references are level 1, and what its module names is level 2
        name = f'{source.__module__}.{source.__qualname__}'
        record.clear(name)
        reached.add(id(source))
        for key, descriptor in _own_citation(source):
            record.add(name, key, descriptor, source.__name__, 1)
        module_file = _module_file(source, package)
        if module_file:
            pending.append((module_file, 1))

    # Breadth first, so that everything is recorded at the shallowest level it is found
    while pending:
        path, depth = pending.popleft()
        if (path in scanned) or ((level is not None) and (depth >= level)):
            continue
        scanned.add(path)

        try:
            targets, decorations = _scan(path, package, failures)
        except (OSError, ValueError) as err:
            # The file that was asked about has to be readable; a module reached below it only has to be reported
            if depth == 0:
                raise
            failures.append(f'{path} ({type(err).__name__}: {err})')
            continue

        # The root file's own decorators state its own references
        if depth == 0:
            for key, descriptor, owner in decorations:
                record.add(name, key, descriptor, owner, 1)

        # Record the references of everything the file uses, and queue the modules that define them
        for target in targets:
            found = _resolve(target, failures)
            if (found is None) or (id(found) in reached):
                continue
            reached.add(id(found))
            for key, descriptor in _own_citation(found):
                record.add(name, key, descriptor, getattr(found, '__name__', target[-1]), depth + 1)
            module_file = _module_file(found, package)
            if module_file:
                pending.append((module_file, depth + 1))

    # One warning for everything that could not be looked at
    if failures:
        shown = '; '.join(failures[:10]) + (f'; and {len(failures) - 10} more' if len(failures) > 10 else '')
        warnings.warn(f'citation_helper could not look at everything, so some references may be missing: {shown}')

    return name


def _scan(path: str, package: str, failures: list[str]) -> tuple[list[tuple[str, ...]], list[tuple[str, str, str]]]:
    """What one file uses of the package, as (module, attribute, ...) paths, and its own literal decorators."""

    # The bytes are parsed, so that a byte-order mark and a coding line are read as Python reads them
    with open(path, 'rb') as handle:
        source = handle.read()
    try:
        tree = ast.parse(source, path)
    except (SyntaxError, ValueError) as err:
        raise ValueError(f'{path} could not be parsed as Python: {err}') from err

    # Every import of the package, at any depth: local name to the (module, attribute) it stands for
    bindings: dict[str, list[tuple[str, str | None]]] = collections.defaultdict(list)
    stars: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ''
            if node.level or not (module == package or module.startswith(package + '.')):
                continue
            for alias in node.names:
                if alias.name == '*':
                    stars.append(module)
                else:
                    bindings[alias.asname or alias.name].append((module, alias.name))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == package or alias.name.startswith(package + '.'):
                    if alias.asname:
                        bindings[alias.asname].append((alias.name, None))
                    else:
                        bindings[package].append((package, None))

    # Which names the file reads off an import, which it reads and never binds, and the attributes read off each
    try:
        imported, unbound, chains = _names_read(tree, package)
    except RecursionError as err:
        raise ValueError(f'{path} nests its expressions too deeply to be read.') from err

    # An imported name is a use only if the file refers to it
    targets: list[tuple[str, ...]] = []
    for local_name, origins in bindings.items():
        if local_name not in imported:
            continue
        for module, attribute in origins:
            if attribute is None:
                targets.extend((module, *chain) for chain in sorted(chains.get(local_name, ())))
            else:
                targets.append((module, attribute))
                targets.extend((module, attribute, *chain) for chain in sorted(chains.get(local_name, ())))

    # Under a star import, so is any name the starred module offers that the file reads and does not bind itself
    for module in stars:
        try:
            starred = importlib.import_module(module)
        except Exception as err:
            # An import can fail in any way that the imported module can
            failures.append(f'{module} ({type(err).__name__}: {err})')
            continue
        offered = getattr(starred, '__all__', None) or [found for found in vars(starred) if not found.startswith('_')]
        targets.extend((module, found) for found in sorted(unbound & set(offered)))

    # The names under which the file knows the decorator
    decorators = {'add_citation'}
    for local_name, origins in bindings.items():
        if any(attribute == 'add_citation' for _, attribute in origins):
            decorators.add(local_name)

    # The file's own decorators, which only arguments written out as strings make readable
    decorations: list[tuple[str, str, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for decorator in node.decorator_list:
            if not isinstance(decorator, ast.Call):
                continue
            called = decorator.func
            called_name = called.id if isinstance(called, ast.Name) else getattr(called, 'attr', '')
            if (called_name not in decorators) or (isinstance(called, ast.Attribute) and called_name != 'add_citation'):
                continue

            # The key and the descriptor, by position or by name
            given: dict[str, ast.expr] = dict(zip(('key', 'descriptor'), decorator.args))
            given.update({keyword.arg: keyword.value for keyword in decorator.keywords if keyword.arg})
            pair = [
                part.value
                for part in (given.get('key'), given.get('descriptor'))
                if isinstance(part, ast.Constant) and isinstance(part.value, str)
            ]
            spelled_out = (len(pair) == 2) and all(part.strip() for part in pair)
            if spelled_out and (len(decorator.args) + len(decorator.keywords) == 2):
                decorations.append((pair[0], pair[1], node.name))
            else:
                failures.append(
                    f'the add_citation decorator on {node.name} in {path} does not spell out a key and a descriptor'
                )

    return targets, decorations


def _names_read(tree: ast.Module, package: str) -> tuple[set[str], set[str], dict[str, set[tuple[str, ...]]]]:
    """The names a file reads off an import of the package, those it reads and never binds, the attributes off each."""

    # What is collected, and the nodes that open a scope of their own
    imported: set[str] = set()
    unbound: set[str] = set()
    chains: dict[str, set[tuple[str, ...]]] = collections.defaultdict(set)
    scope_nodes = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
    comprehensions = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

    def where_bound(name: str, enclosing: list[dict]) -> str:
        """How the innermost binding of a name was made: 'import', 'local', or 'unbound'."""

        # A name declared global is looked up at the top of the file
        if name in enclosing[-1]['global']:
            candidates = [enclosing[0]]
        else:
            # The scope itself, then the functions around it (a class body is not one of them), then the file
            candidates = [enclosing[-1]]
            candidates += [scope for scope in reversed(enclosing[1:-1]) if scope['kind'] != 'class']
            candidates += [enclosing[0]]
        for scope in candidates:
            if name in scope['imported']:
                return 'import'
            if name in scope['bound']:
                return 'local'

        return 'unbound'

    def visit(node: ast.AST, enclosing: list[dict]) -> None:
        """Record what one node reads, in the scopes that enclose it."""

        if isinstance(node, scope_nodes + comprehensions):
            # What is evaluated outside the new scope, and what inside it
            if isinstance(node, ast.Lambda):
                outside: list[ast.AST] = [*node.args.defaults, *[d for d in node.args.kw_defaults if d]]
                inside: list[ast.AST] = [node.body]
            elif isinstance(node, ast.ClassDef):
                outside = [*node.decorator_list, *node.bases, *node.keywords]
                inside = list(node.body)
            elif isinstance(node, comprehensions):
                outside = [node.generators[0].iter]
                inside = [child for child in ast.iter_child_nodes(node)]
            else:
                arguments = node.args
                every = [
                    *arguments.posonlyargs,
                    *arguments.args,
                    *arguments.kwonlyargs,
                    arguments.vararg,
                    arguments.kwarg,
                ]
                outside = [*node.decorator_list, *arguments.defaults, *[d for d in arguments.kw_defaults if d]]
                outside += [argument.annotation for argument in every if argument and argument.annotation]
                outside += [node.returns] if node.returns else []
                inside = list(node.body)
            for part in outside:
                visit(part, enclosing)
            scope = _bindings_of(node, package)
            for part in inside:
                visit(part, [*enclosing, scope])
            return

        if isinstance(node, ast.Attribute):
            # An attribute path read off a name, such as sp.kernel.spin.spin
            attributes = []
            inner: ast.expr = node
            while isinstance(inner, ast.Attribute):
                attributes.append(inner.attr)
                inner = inner.value
            if isinstance(inner, ast.Name) and where_bound(inner.id, enclosing) == 'import':
                chains[inner.id].add(tuple(reversed(attributes)))

        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            how = where_bound(node.id, enclosing)
            if how == 'import':
                imported.add(node.id)
            elif how == 'unbound':
                unbound.add(node.id)

        for child in ast.iter_child_nodes(node):
            visit(child, enclosing)

    # What a function binds after declaring it global is bound at the top of the file
    file_scope = _bindings_of(tree, package)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            inner_scope = _bindings_of(node, package)
            file_scope['bound'] |= inner_scope['made_global']
            file_scope['imported'] |= inner_scope['imported_global']

    for statement in tree.body:
        visit(statement, [file_scope])

    return imported, unbound, chains


def _bindings_of(node: ast.AST, package: str) -> dict:
    """The names one scope binds itself: all of them, those an import of the package binds, those it makes global."""

    # The names found, sorted by how the scope binds them
    bound: set[str] = set()
    imported: set[str] = set()
    declared_global: set[str] = set()
    declared_nonlocal: set[str] = set()
    comprehensions = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

    # The arguments of a function, and the loop variables of a comprehension
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        arguments = node.args
        every = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs, arguments.vararg, arguments.kwarg]
        bound.update(argument.arg for argument in every if argument)
    if isinstance(node, comprehensions):
        pending: list[ast.AST] = [generator.target for generator in node.generators]
        kind = 'function'
    elif isinstance(node, ast.Lambda):
        pending = [node.body]
        kind = 'function'
    else:
        pending = list(getattr(node, 'body', []))
        kind = 'class' if isinstance(node, ast.ClassDef) else 'function'

    # Everything the scope's own statements bind, without going into the scopes nested in it
    while pending:
        item = pending.pop()
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(item.name)
            continue
        if isinstance(item, ast.Lambda):
            continue
        if isinstance(item, comprehensions):
            # A walrus inside a comprehension binds in the scope around the comprehension
            bound.update(
                inner.target.id
                for inner in ast.walk(item)
                if isinstance(inner, ast.NamedExpr) and isinstance(inner.target, ast.Name)
            )
            continue
        if isinstance(item, ast.AnnAssign) and (item.value is None) and isinstance(node, (ast.Module, ast.ClassDef)):
            # An annotation with no value binds nothing at the top of a file or of a class
            pending.append(item.annotation)
            continue
        if isinstance(item, ast.Import):
            for alias in item.names:
                local_name = alias.asname or alias.name.split('.')[0]
                bound.add(local_name)
                if alias.name == package or alias.name.startswith(package + '.'):
                    imported.add(local_name)
        elif isinstance(item, ast.ImportFrom):
            module = item.module or ''
            names = {alias.asname or alias.name for alias in item.names if alias.name != '*'}
            bound.update(names)
            if (not item.level) and (module == package or module.startswith(package + '.')):
                imported.update(names)
        elif isinstance(item, ast.Global):
            declared_global.update(item.names)
        elif isinstance(item, ast.Nonlocal):
            declared_nonlocal.update(item.names)
        elif isinstance(item, ast.Name) and isinstance(item.ctx, (ast.Store, ast.Del)):
            bound.add(item.id)
        elif isinstance(item, ast.ExceptHandler) and item.name:
            bound.add(item.name)
        elif isinstance(item, (ast.MatchAs, ast.MatchStar)) and item.name:
            bound.add(item.name)
        elif isinstance(item, ast.MatchMapping) and item.rest:
            bound.add(item.rest)
        pending.extend(ast.iter_child_nodes(item))

    # A name declared global or nonlocal belongs to another scope: the file's, or an enclosing function's
    elsewhere = declared_global | declared_nonlocal

    return {
        'kind': kind,
        'bound': bound - elsewhere,
        'imported': imported - elsewhere,
        'global': declared_global,
        'made_global': bound & declared_global,
        'imported_global': imported & declared_global,
    }


def _resolve(target: tuple[str, ...], failures: list[str]) -> object | None:
    """The object at the end of a (module, attribute, ...) path, or None when it cannot be imported."""

    try:
        found: object = importlib.import_module(target[0])
        for attribute in target[1:]:
            # The path is followed through modules to the first thing that is not one
            if not isinstance(found, types.ModuleType):
                break
            try:
                found = getattr(found, attribute)
            except AttributeError:
                found = importlib.import_module(f'{found.__name__}.{attribute}')
    except Exception as err:
        # An import can fail in any way that the imported module can
        failures.append(f'{".".join(target)} ({type(err).__name__}: {err})')
        return None

    return found


def _own_citation(found: object) -> list[tuple[str, str]]:
    """The (key, descriptor) pairs that add_citation() gave an object itself; empty when it has none."""

    # The object's own attribute, as add_citation() reads it: a class does not answer for its base
    try:
        pairs = vars(found).get('citation')
    except TypeError:
        return []
    if not isinstance(pairs, (list, tuple)):
        return []

    # Only well-formed pairs of two strings count
    return [
        (pair[0], pair[1])
        for pair in pairs
        if isinstance(pair, tuple) and (len(pair) == 2) and all(isinstance(part, str) for part in pair)
    ]


def _module_file(found: object, package: str) -> str:
    """The file that defines a function or a class of the package; empty for anything else."""

    # Only a function or a class defined in the package has a file here
    if not (inspect.isfunction(found) or inspect.isclass(found)):
        return ''

    module_name = getattr(found, '__module__', None) or ''
    if not (module_name == package or module_name.startswith(package + '.')):
        return ''

    # The file of the module that defines it
    module_file = getattr(sys.modules.get(module_name), '__file__', None)

    return os.path.abspath(module_file) if module_file else ''


def _grumble(source: object, level: int | None) -> None:
    """Consistency enforcement for citation_helper."""

    if isinstance(source, (str, os.PathLike)):
        if not os.path.isfile(source):
            raise ValueError(f'source must name an existing file, and {os.fspath(source)} does not.')
    elif not (inspect.isfunction(source) or inspect.isclass(source)):
        raise ValueError('source must be the path of a Python file, a function or a class.')

    if (level is not None) and (isinstance(level, bool) or (not isinstance(level, int)) or (level < 1)):
        raise ValueError('level must be a positive integer or None.')
