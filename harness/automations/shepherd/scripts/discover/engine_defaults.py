"""What an engine's own parser takes for an option that is not given, read from the sources a sample kept.

vLLM prints only the arguments that differ from what make_arg_parser gives without them. An option that a launch command
gives and the server does not print therefore cannot be proven by the log: the server ran with the default, and only
the sources say what that is. They are read as syntax trees; nothing in them is imported or run. Where they do not say it in one plain
way, the answer is that it cannot be told, with why.

A default is read only where it is written as a literal, as Field(default=literal) or field(default=literal), or as
OtherClass.field, followed at most twice. Each place that gives the option a default has to be readable, and all of them
have to say the same: the add_argument call, the config class's field whose keywords it takes, an assignment to those
keywords, and EngineArgs' own field.

    unprinted(Sources(folder), option, words)  what shows that the command's words are the default

``folder`` is the folder of a sample's vLLM sources, the one that holds the vllm package.
"""

import ast
import functools
import re
from pathlib import Path

# the two files that register the arguments of the server's parser
ENGINE = "engine/arg_utils.py"
FRONTEND = "entrypoints/common/cli_args.py"
# how many times one OtherClass.field may lead to another
HOPS = 2
# methods of a keyword mapping that only read it
READING = {"items", "keys", "values", "get", "copy"}


class Unread(Exception):
    """The sources do not say the default in a way that can be read."""


class NotRegistered(Unread):
    """No argument of the parser is stored under the name."""


class Sources:
    """A sample's vLLM sources, read as they are asked for."""

    def __init__(self, folder):
        self.package = Path(folder) / "vllm"
        self.trees, self.texts = {}, {}

    def text(self, relative):
        if relative not in self.texts:
            try:
                self.texts[relative] = (self.package / relative).read_text()
            except (OSError, UnicodeDecodeError) as error:
                raise Unread(
                    f"the sample's vllm/{relative} cannot be read ({type(error).__name__})"
                ) from None
        return self.texts[relative]

    def tree(self, relative):
        if relative not in self.trees:
            try:
                self.trees[relative] = ast.parse(self.text(relative))
            except (SyntaxError, ValueError, RecursionError, MemoryError) as error:
                raise Unread(
                    f"the sample's vllm/{relative} cannot be parsed ({type(error).__name__})"
                ) from None
        return self.trees[relative]

    @functools.cached_property
    def files(self):
        return sorted(path.relative_to(self.package).as_posix() for path in self.package.rglob("*.py"))

    def place(self, relative, node):
        return f"vllm/{relative}:{node.lineno}"

    def the_class(self, name):
        """(file, node) of the one class of the package with this name."""
        declared = re.compile(rf"^[ \t]*class {re.escape(name)}\b", re.MULTILINE)
        found = [
            (relative, node)
            for relative in self.files
            if declared.search(self.text(relative))
            for node in ast.walk(self.tree(relative))
            if isinstance(node, ast.ClassDef) and node.name == name
        ]
        if len(found) != 1:
            raise Unread(
                f"{len(found) or 'no'} class{'es' if found else ''} named {name} in the sample's sources"
            )
        return found[0]


def declared(node, name):
    """The statements of a class body that declare the field ``name``."""
    return [
        item
        for item in node.body
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and item.target.id == name
    ]


def the_field(sources, cls, name):
    """(file, statement) of the field ``name`` as the class ``cls`` itself declares it."""
    relative, node = sources.the_class(cls)
    found = declared(node, name)
    if len(found) != 1:
        raise Unread(f"class {cls} declares {'no' if not found else 'more than one'} field {name}")
    if found[0].value is None:
        raise Unread(f"{sources.place(relative, found[0])} gives the field no default")
    return relative, found[0]


def literal(node, where):
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, RecursionError, MemoryError):
        raise Unread(f"the default at {where} is not a written value") from None


def evaluated(sources, relative, node, seen=()):
    """(the value of a default's expression, the places it was read from)."""
    where = sources.place(relative, node)
    if isinstance(node, ast.Call):
        called = getattr(node.func, "attr", getattr(node.func, "id", None))
        words = {word.arg: word.value for word in node.keywords}
        if called not in ("Field", "field") or "default" not in words or "default_factory" in words:
            raise Unread(f"the default at {where} is made by a call")
        return literal(words["default"], where), [where]
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        leads_to = (node.value.id, node.attr)
        if node.value.id == "argparse":
            raise Unread(f"the default at {where} is argparse's own marker")
        if leads_to in seen:
            raise Unread(f"the default at {where} refers back to itself")
        if len(seen) == HOPS:
            raise Unread(f"the default at {where} is more than {HOPS} references away")
        other, statement = the_field(sources, *leads_to)
        value, places = evaluated(sources, other, statement.value, (*seen, leads_to))
        return value, [where, *places]
    return literal(node, where), [where]


def constant(node):
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def touched(node, mapping):
    """Whether the expression ``node`` is the name ``mapping`` or an entry of it."""
    while isinstance(node, ast.Subscript):
        node = node.value
    return isinstance(node, ast.Name) and node.id == mapping


def default_writes(function, mapping, key):
    """The expressions assigned to the "default" of one entry of a keyword mapping: ``mapping[key]["default"]``, or
    ``mapping["default"]`` where ``key`` is None and the name holds the entry itself. Anything else that could change
    the entry's default refuses."""
    depth = 1 if key is None else 2
    found = []
    for node in ast.walk(function):
        if isinstance(node, ast.Assign | ast.AugAssign | ast.AnnAssign | ast.Delete):
            targets = node.targets if isinstance(node, ast.Assign | ast.Delete) else [node.target]
            for target in targets:
                if not (isinstance(target, ast.Subscript) and touched(target, mapping)):
                    continue
                keys = []
                while isinstance(target, ast.Subscript):
                    keys.insert(0, constant(target.slice))
                    target = target.value
                if key is not None and keys[0] != key:
                    if keys[0] is None:
                        raise Unread(f"line {node.lineno} changes an entry that is not named")
                    continue
                if len(keys) < depth or keys[depth - 1] is None:
                    raise Unread(f"line {node.lineno} replaces the keywords of the argument")
                if keys[depth - 1] != "default":
                    continue
                if len(keys) != depth or not isinstance(node, ast.Assign):
                    raise Unread(f"line {node.lineno} changes the default in place")
                found.append(node.value)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr not in READING
        ):
            owner = node.func.value
            if not touched(owner, mapping):
                continue
            keys = []
            while isinstance(owner, ast.Subscript):
                keys.insert(0, constant(owner.slice))
                owner = owner.value
            named = keys[: depth - 1] == ([] if key is None else [key])
            # a call on the entry itself, or on its default, can change what the default is
            if named and (len(keys) < depth or keys[depth - 1] in (None, "default")):
                raise Unread(f"line {node.lineno} changes the keywords of the argument by a call")
    return found


def passed_on(function, mapping, to=()):
    """Refuses where a keyword mapping is handed to a call that could change it."""
    for node in ast.walk(function):
        if isinstance(node, ast.Call):
            called = getattr(node.func, "attr", getattr(node.func, "id", None))
            handed = [*node.args, *(word.value for word in node.keywords if word.arg is not None)]
            if called not in ("add_argument", *to) and any(
                isinstance(one, ast.Name | ast.Subscript) and touched(one, mapping) for one in handed
            ):
                raise Unread(f"line {node.lineno} hands the argument's keywords to {called}")


def assigned(function):
    """{name: the expressions assigned to it} of the plain assignments of a function."""
    found = {}
    for node in ast.walk(function):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    found.setdefault(target.id, []).append(node.value)
    return found


def kwargs_of(node):
    """The class of ``get_kwargs(Class)``, or None."""
    if (
        isinstance(node, ast.Call)
        and getattr(node.func, "attr", getattr(node.func, "id", None)) == "get_kwargs"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Name)
    ):
        return node.args[0].id
    return None


def spread(relative, function, names, node, line):
    """The givers of a default that the keywords ``**node`` of an add_argument call carry. A giver is a config class's
    field, ("field", class, name), or an expression written in ``relative``, (relative, expression)."""
    if isinstance(node, ast.Dict):
        found = []
        for key, value in zip(node.keys, node.values):
            if key is None:
                found += spread(relative, function, names, value, line)
            elif constant(key) is None:
                raise Unread(f"line {line} gives a keyword that is not named")
            elif key.value == "default":
                # written in place of what is spread before it; both are still asked to say the same
                found.append((relative, value))
        return found
    if isinstance(node, ast.Name):
        if len(values := names.get(node.id, [])) != 1:
            raise Unread(f"line {line} takes keywords from a name that is not assigned once")
        passed_on(function, node.id)
        writes = [(relative, one) for one in default_writes(function, node.id, None)]
        return writes + spread(relative, function, names, values[0], line)
    if isinstance(node, ast.Subscript) and (field := constant(node.slice)) is not None:
        holder = node.value
        if cls := kwargs_of(holder):
            return [("field", cls, field)]
        if isinstance(holder, ast.Name) and len(values := names.get(holder.id, [])) == 1:
            if cls := kwargs_of(values[0]):
                passed_on(function, holder.id)
                writes = [(relative, one) for one in default_writes(function, holder.id, field)]
                return [("field", cls, field), *writes]
    raise Unread(f"line {line} takes keywords that are not read")


def destination(call):
    """The name an add_argument call stores under, None for a positional one."""
    words = {word.arg: word.value for word in call.keywords}
    if "dest" in words:
        if (dest := constant(words["dest"])) is None:
            raise Unread(f"line {call.lineno} registers an argument under a name that is computed")
        return dest
    if any(constant(flag) is None for flag in call.args):
        raise Unread(f"line {call.lineno} registers an argument under a name that is computed")
    flags = [flag.value for flag in call.args]
    longs = [flag for flag in flags if flag.startswith("--")]
    if not longs:
        return None
    return longs[0][2:].replace("-", "_")


def loop_of(function):
    """(the name that holds get_kwargs(cls), the add_argument call) of a method that registers every field of its class
    in one loop, or None."""
    for loop in ast.walk(function):
        over = loop.iter if isinstance(loop, ast.For) else None
        if not (
            isinstance(over, ast.Call)
            and isinstance(over.func, ast.Attribute)
            and over.func.attr == "items"
            and isinstance(over.func.value, ast.Name)
        ):
            continue
        for node in ast.walk(loop):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "add_argument":
                if any(isinstance(flag, ast.JoinedStr) for flag in node.args):
                    return over.func.value.id, node
    return None


def calls(sources, relative, function, name):
    """[(place, givers)] of the add_argument calls of a function that store under ``name``."""
    names, loop, found = assigned(function), loop_of(function), []
    for node in ast.walk(function):
        if not (isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "add_argument"):
            continue
        if (loop and node is loop[1]) or destination(node) != name:
            continue
        givers = []
        for word in node.keywords:
            if word.arg == "default":
                givers.append((relative, word.value))
            elif word.arg is None:
                givers += spread(relative, function, names, word.value, node.lineno)
        if not givers:
            raise Unread(f"{sources.place(relative, node)} writes no default")
        found.append((sources.place(relative, node), givers))
    return found


def methods(node, name):
    return [item for item in node.body if isinstance(item, ast.FunctionDef) and item.name == name]


def classes(tree):
    return {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}


def lineage(known, name):
    """The class and its bases that the same file declares."""
    found, asked = [], [name]
    while asked:
        one = asked.pop()
        if one in known and one not in found:
            found.append(one)
            asked += [base.id for base in known[one].bases if isinstance(base, ast.Name)]
    return found


def engine_registrations(sources, name):
    """[(place, givers)] of the engine's arguments stored under ``name``."""
    found = []
    for node in classes(sources.tree(ENGINE)).values():
        for function in methods(node, "add_cli_args"):
            if loop_of(function):
                raise Unread(f"vllm/{ENGINE} registers arguments in a loop")
            found += calls(sources, ENGINE, function, name)
    return found


def frontend_registrations(sources, name):
    """The same of the server's own arguments: make_arg_parser's calls, and the fields a class registers in a loop."""
    tree, found = sources.tree(FRONTEND), []
    for function in tree.body:
        if isinstance(function, ast.FunctionDef) and function.name == "make_arg_parser":
            found += calls(sources, FRONTEND, function, name)
    known = classes(tree)
    looped = {}  # the classes whose fields the loop registers
    for cls in known:
        if any(methods(known[one], "add_cli_args") for one in lineage(known, cls)):
            looped |= dict.fromkeys(lineage(known, cls))
    givers, place = [], None
    for cls in looped:
        for function in methods(known[cls], "add_cli_args"):
            if not (loop := loop_of(function)):
                raise Unread(f"vllm/{FRONTEND} registers the fields of {cls} in a way that is not read")
            passed_on(function, loop[0], to=("_customize_cli_kwargs",))
            givers += [(FRONTEND, one) for one in default_writes(function, loop[0], name)]
        for function in methods(known[cls], "_customize_cli_kwargs"):
            for mapping in [argument.arg for argument in function.args.args[1:]]:
                passed_on(function, mapping, to=("_customize_cli_kwargs",))
                givers += [(FRONTEND, one) for one in default_writes(function, mapping, name)]
        for statement in declared(known[cls], name):
            place = place or sources.place(FRONTEND, statement)
            givers.append(("field", cls, name))
    if place:
        found.append((place, givers))
    return found


def engine_fields(sources, name):
    """What EngineArgs and the classes that register arguments beside it say in a field of their own of this name."""
    known, found = classes(sources.tree(ENGINE)), {}
    for cls, node in known.items():
        if methods(node, "add_cli_args"):
            for one in lineage(known, cls):
                found |= {
                    statement.lineno: (ENGINE, statement.value)
                    for statement in declared(known[one], name)
                    if statement.value is not None
                }
    return list(found.values())


def set_elsewhere(sources, name):
    """Refuses where something that builds the parser sets the default after the argument is registered: the two files
    that register, and a platform's hook on the parser. What another program or a later step sets does not change what
    the server compares with."""
    platforms = [relative for relative in sources.files if relative.startswith("platforms/")]
    for relative in (ENGINE, FRONTEND, *platforms):
        if "set_defaults" not in sources.text(relative):
            continue
        for node in ast.walk(sources.tree(relative)):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "set_defaults":
                if node.args or any(word.arg in (name, None) for word in node.keywords):
                    raise Unread(
                        f"{sources.place(relative, node)} sets defaults after the arguments are registered"
                    )


def default_of(sources, name):
    """(the default of the argument stored under ``name``, the places that give it)."""
    found = engine_registrations(sources, name) + frontend_registrations(sources, name)
    if not found:
        raise NotRegistered(f"no argument of the sample's parser is stored under {name}")
    if len(found) > 1:
        raise Unread(f"{name} is registered more than once, at {', '.join(place for place, _ in found)}")
    set_elsewhere(sources, name)
    place, givers = found[0]
    values, places = [], [place]
    for giver in givers + engine_fields(sources, name):
        if giver[0] == "field":
            relative, statement = the_field(sources, giver[1], giver[2])
            giver = (relative, statement.value)
        value, read = evaluated(sources, *giver)
        values.append(value)
        places += read
    places = list(dict.fromkeys(places))
    if len({(type(value).__name__, repr(value)) for value in values}) != 1:
        said = ", ".join(sorted({repr(value) for value in values}))
        raise Unread(f"the sample's sources give {name} different defaults ({said}) at {', '.join(places)}")
    return values[0], places


def same(word, value):
    """Whether a word of the command says the value."""
    if isinstance(value, bool):
        return word.lower() == str(value).lower()
    if isinstance(value, int | float):
        try:
            return float(word) == value
        except ValueError:
            return False
    return isinstance(value, str) and word == value


def unprinted(sources, option, words):
    """For ``--option words`` of a command, which the server did not print: {"option", "value", "sources"} where the
    sources' parser takes exactly that without it. ``option`` is written with underscores, ``words`` are the words that
    follow it. Unread says why it cannot be told."""
    if any("${" in word or word.startswith(("{", "[")) for word in words):
        raise Unread("its value in the command is not one that can be held against a default")
    negated = False
    try:
        value, places = default_of(sources, option)
    except NotRegistered:
        if words or not option.startswith("no_"):
            raise
        value, places = default_of(sources, option[3:])  # --no-x stores x as False
        negated = True
    if not words:
        shown = value is (not negated)
    elif isinstance(value, list | tuple):
        shown = len(value) == len(words) and all(map(same, words, value))
    else:
        shown = len(words) == 1 and same(words[0], value)
    if not shown:
        raise Unread(
            f"the command's value is not the default the sample's sources give, {value!r} at {', '.join(places)}"
        )
    return {"option": option, "value": value, "sources": places}
