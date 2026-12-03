"""The schema engine: node types and the validator. It knows nothing about PIV.

A schema is a tree of three node types:

* :class:`Field`, one leaf value (a number, a name, a list of leaves);
* :class:`Block`, a mapping with a fixed key set, or an open mapping whose keys
  are free (camera numbers) and whose values share one spec;
* :class:`Tagged`, a mapping whose allowed keys depend on one discriminator key
  (an outlier entry's ``type``, an infill pass's ``method``).

A key is required when its spec has no ``default``. The validator walks a whole
document once, collects every :class:`Issue` and builds the normalised document
alongside: enumerated names case-folded, absent optional keys filled with their one
default, open-mapping keys converted to their declared type. Nothing else changes:
lists stay lists and numbers keep the type they were written with, so the
normalised document saves back to plain YAML and reads bit-for-bit the same.
"""

from __future__ import annotations

import copy
import dataclasses
import difflib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

import yaml

# Similarity a misspelt name needs to a valid one before the hint suggests it
# (difflib ratio). 'treshold' -> 'threshold' scores 0.94 and 'n_neighbours' ->
# 'n_neighbors' 0.96; 0.6 is difflib's own default cutoff.
SUGGEST_CUTOFF = 0.6

# Path shown for a problem with the document as a whole (an empty file, a list).
ROOT_PATH = "<root>"

# Hint for an unknown key in a mapping that allows no keys at all: an empty
# "allowed here" list would tell the user nothing.
NOTHING_ALLOWED_HINT = "nothing belongs here; delete it"


class _Marker:
    """A named sentinel, so a spec can say "no value" distinctly from None."""

    def __init__(self, name: str) -> None:
        self._name = name

    def __repr__(self) -> str:
        return self._name


REQUIRED = _Marker("REQUIRED")
"""``default`` of a key that must be present: it has no default."""

UNFILLED = _Marker("UNFILLED")
"""``default`` of an optional key that stays out of the normalised document when absent."""

NO_TEMPLATE = _Marker("NO_TEMPLATE")
"""``template`` of a key a fresh config does not write."""


@dataclass(frozen=True)
class Issue:
    """One problem in a config document.

    Attributes
    ----------
    path : str
        Dotted key path with list indices, e.g. ``outlier_detection.methods[0].treshold``.
    message : str
        What is wrong.
    hint : str
        How to fix it: the nearest valid name, the replacement of a removed value,
        the value a fresh config has. Empty when there is nothing to add.
    """

    path: str
    message: str
    hint: str = ""

    def __str__(self) -> str:
        return f"{self.path}: {self.message}" + (f" ({self.hint})" if self.hint else "")


LeafCheck = Callable[[Any], Optional[str]]
"""A leaf's own rule: the value in, an error message out (None when it passes)."""


def odd_size_problem(value: Union[int, List[int]]) -> Optional[str]:
    """The refusal of a size with an even side, or None when every side is odd.

    The one odd-size rule: a ``Field(odd=True)`` and the filter kernel sizes
    (one whole number, or ``[height, width]``) both refuse with it. A kernel
    needs a centre pixel, so an even side is refused naming the odd sizes either
    side, only the even sides moved, never rounded to one of them:
    ``[4, 7] must be odd: use [3, 7] or [5, 7]``.
    """
    sides = value if isinstance(value, list) else [value]
    if all(side % 2 for side in sides):
        return None
    below = [side if side % 2 else side - 1 for side in sides]
    above = [side if side % 2 else side + 1 for side in sides]
    if not isinstance(value, list):
        return f"{value!r} must be odd: use {below[0]!r} or {above[0]!r}"
    return f"{value!r} must be odd: use {below!r} or {above!r}"


FittedTemplate = Callable[[Mapping[str, Any]], Optional[Tuple[Any, str]]]
"""For a missing key: its enclosing block as written in, and out the value its hint
suggests with the reason shown after it, or None when the template value fits."""


@dataclass(frozen=True)
class Field:
    """One leaf value.

    Attributes
    ----------
    kind : str
        ``bool``, ``int``, ``float`` (an int is accepted and kept as written),
        ``str``, ``list`` (each entry checked against ``item``) or ``any``.
    template : Any
        The value a fresh config writes; for a key inside a list entry, the value a
        new entry is pre-filled with. ``NO_TEMPLATE`` when nothing writes it.
    default : Any
        ``REQUIRED`` (the key must be present), ``UNFILLED`` (optional, left out
        when absent) or the one value an absent optional key takes.
    in_template : bool
        Whether a fresh config writes the key.
    choices : tuple
        The allowed values, after case folding.
    advertised : callable or None
        The allowed values the messages name (in a refusal's list, a "did you
        mean" and a missing key's hint), read each time a message is built; a
        value left out is still accepted. None names every choice.
    fold : str or None
        ``"lower"`` or ``"upper"``: an enumerated name accepted in any case and
        stored folded.
    removed : Mapping
        Values no longer accepted, each mapped to the hint naming what replaced it.
    lo, hi, lo_open, hi_open : numeric bounds; open means the bound is excluded.
    odd : bool
        An integer that must be odd, refused by :func:`odd_size_problem`. Its
        bounds must be closed and odd, so the odd values that rule names either
        side of an even value inside them are inside them too.
    pattern : str or None
        Regular expression a text value must contain a match of.
    nullable : bool
        Whether ``null`` is a legal value.
    item : spec or None
        The spec of every list entry.
    length, min_len : exact and least list length.
    check : LeafCheck or None
        A rule the kinds above cannot say (a number written as text, say).
    fitted_template : FittedTemplate or None
        For a missing key whose template value a cross-key rule can refuse (a
        per-pass list against this config's passes): the value the hint suggests
        instead, so a hint never names a value the schema refuses.
    doc : str
        The comment written above the key in the template.
    inline : bool
        Write ``doc`` after the value on the key's own line instead of above it.
    """

    kind: str
    template: Any = NO_TEMPLATE
    default: Any = REQUIRED
    in_template: bool = True
    choices: Tuple[Any, ...] = ()
    advertised: Optional[Callable[[], Tuple[Any, ...]]] = None
    fold: Optional[str] = None
    removed: Mapping[Any, str] = field(default_factory=dict)
    lo: Optional[float] = None
    hi: Optional[float] = None
    lo_open: bool = False
    hi_open: bool = False
    odd: bool = False
    pattern: Optional[str] = None
    nullable: bool = False
    item: Optional["Spec"] = None
    length: Optional[int] = None
    min_len: int = 0
    check: Optional[LeafCheck] = None
    fitted_template: Optional[FittedTemplate] = None
    doc: str = ""
    inline: bool = False

    def __post_init__(self) -> None:
        if not self.odd:
            return
        for name, bound, is_open in (
            ("lo", self.lo, self.lo_open),
            ("hi", self.hi, self.hi_open),
        ):
            if bound is not None and (is_open or bound % 2 == 0):
                raise ValueError(
                    f"schema bug: an odd field's {name} must be a closed odd "
                    f"bound, got {bound!r}{' (open)' if is_open else ''}"
                )


BlockCheck = Callable[[dict, str], List[Issue]]
"""A cross-key rule over a normalised block: the block and its path in, issues out."""


@dataclass(frozen=True)
class Block:
    """A mapping.

    With ``fields`` it has a fixed key set; with ``values`` it is an open mapping
    whose keys are checked against ``keys`` and whose values all follow ``values``.

    Attributes
    ----------
    fields : Mapping
        Key to spec, in the order the template writes them.
    doc : str
        The comment the template writes as the first lines of the block's body;
        for a ``commented_example`` block, above its commented-out key.
    in_template : bool
        Whether a fresh config writes the block.
    optional : bool
        The block may be absent; it then stays out of the normalised document.
    commented_example : bool
        The template writes the block commented out, as an example to uncomment.
    removed : Mapping
        Keys no longer accepted, each mapped to the hint saying why and what to do.
    unknown_hint : str
        Hint for every unknown key in this block, in place of the nearest name.
    other_keys : bool
        Keys besides ``fields`` are allowed and left unchecked, for a reader that
        ignores them; they stay in the normalised block as written.
    checks : tuple of BlockCheck
        Cross-key rules, run on the normalised block.
    keys : Field or None
        Open mapping: the spec of each key.
    values : spec or None
        Open mapping: the spec of each value.
    """

    fields: Mapping[str, "Spec"] = field(default_factory=dict)
    doc: str = ""
    in_template: bool = True
    optional: bool = False
    commented_example: bool = False
    removed: Mapping[str, str] = field(default_factory=dict)
    unknown_hint: str = ""
    other_keys: bool = False
    checks: Tuple[BlockCheck, ...] = ()
    keys: Optional[Field] = None
    values: Optional["Spec"] = None


@dataclass(frozen=True)
class Tagged:
    """A mapping whose keys depend on its ``tag`` key's value.

    The tag is an enumerated name, accepted in any case and stored lower-case.
    Each variant is a :class:`Block` of the keys that value allows, on top of
    ``common``.

    Attributes
    ----------
    tag : str
        The discriminator key (``type``, ``method``).
    variants : Mapping
        Tag value to the Block of its keys.
    common : Mapping
        Keys every variant has (an infill final pass's ``enabled``).
    removed : Mapping
        Tag values no longer accepted, each mapped to the hint naming the replacement.
    template : Any
        The entry a fresh config writes, when the template has one (an infill pass).
    in_template : bool
        Whether a fresh config writes the entry.
    nullable : bool
        Whether ``null`` is a legal value (nothing chosen yet).
    """

    tag: str
    variants: Mapping[str, Block]
    common: Mapping[str, "Spec"] = field(default_factory=dict)
    removed: Mapping[str, str] = field(default_factory=dict)
    template: Any = NO_TEMPLATE
    in_template: bool = True
    nullable: bool = False


Spec = Union[Field, Block, Tagged]


def join_path(path: str, key: Any) -> str:
    """``path.key``, or ``key`` at the top level."""
    return f"{path}.{key}" if path else str(key)


def nearest_hint(name: Any, allowed) -> str:
    """``did you mean 'x'?`` for the closest allowed name, or '' when none is close."""
    match = difflib.get_close_matches(
        str(name), [str(a) for a in allowed], n=1, cutoff=SUGGEST_CUTOFF
    )
    return f"did you mean '{match[0]}'?" if match else ""


def no_parameters_hint(name: Any) -> str:
    """The hint for any key under an entry whose ``name`` takes no parameters."""
    return f"'{name}' takes no parameters; delete it"


def _shown(value: Any) -> str:
    """A value as an issue message shows it, with its type; null is named once."""
    if value is None:
        return "null"
    return f"{type(value).__name__} {value!r}"


def _listed(values) -> str:
    return ", ".join(str(v) for v in values)


def _named_choices(spec: Field) -> Tuple[Any, ...]:
    """The allowed values of ``spec`` its messages name (``Field.advertised``)."""
    return spec.advertised() if spec.advertised is not None else spec.choices


def template_value(spec: Spec) -> Any:
    """The value ``spec`` has in a fresh config, as plain data (a new copy).

    Raises
    ------
    ValueError
        A template key whose spec gives no template value: a schema bug.
    """
    if isinstance(spec, Field):
        if spec.template is NO_TEMPLATE:
            raise ValueError(
                f"schema bug: template key of kind {spec.kind} has no template value"
            )
        return copy.deepcopy(spec.template)
    if isinstance(spec, Block):
        if spec.values is not None:
            return {}
        return {
            key: template_value(sub)
            for key, sub in spec.fields.items()
            if getattr(sub, "in_template", True)
        }
    if spec.template is NO_TEMPLATE:
        raise ValueError(
            f"schema bug: tagged entry on {spec.tag!r} has no template value"
        )
    return copy.deepcopy(spec.template)


MissingHint = Callable[[Spec, str, str, Mapping[str, Any]], str]
"""The hint for a required section, entry or key that is absent:
``(spec, path, key, block) -> hint``, where ``block`` is the mapping as written
that lacks ``key``. A schema whose files are not made by ``pivtools-cli init``
names its own fix through it."""

FRESH_CONFIG_SECTION_HINT = "a fresh config from `pivtools-cli init` has it"


def config_missing_hint(
    spec: Spec, path: str, key: str, block: Mapping[str, Any]
) -> str:
    """config.yaml's hint for an absent required node: what a fresh config holds."""
    if isinstance(spec, Block):
        return FRESH_CONFIG_SECTION_HINT
    if isinstance(spec, Tagged):
        return ""
    return _missing_hint(spec, key, block)


class Validator:
    """One walk over one document: collects issues and builds the normalised copy.

    ``missing_hint`` words the hint for every required section, entry or key the
    document lacks (:data:`MissingHint`); config.yaml's is the default.
    """

    def __init__(self, missing_hint: MissingHint = config_missing_hint) -> None:
        self.issues: List[Issue] = []
        self.missing_hint = missing_hint

    def add(self, path: str, message: str, hint: str = "") -> None:
        self.issues.append(Issue(path or ROOT_PATH, message, hint))

    # ------------------------------------------------------------------ leaves

    def leaf(self, spec: Field, value: Any, path: str) -> Any:
        if value is None:
            if spec.nullable:
                return None
            self.add(path, f"must not be null (expected {spec.kind})")
            return value
        if not self._kind_ok(spec, value, path):
            return value
        if spec.kind == "list":
            return self._list(spec, value, path)
        # A refused name is shown as written and matched folded, as a tag is.
        written = value
        if spec.fold is not None and isinstance(value, str):
            value = value.lower() if spec.fold == "lower" else value.upper()
        if spec.choices and value not in spec.choices:
            named = _named_choices(spec)
            hint = spec.removed.get(value) or nearest_hint(value, named)
            self.add(path, f"{written!r} is not one of {_listed(named)}", hint)
            return value
        self._bounds(spec, value, path)
        if spec.check is not None:
            problem = spec.check(value)
            if problem:
                self.add(path, problem)
        # An 'any' value may be a list or mapping: copy it, so the normalised
        # document never shares a mutable object with the input.
        return copy.deepcopy(value) if spec.kind == "any" else value

    def _kind_ok(self, spec: Field, value: Any, path: str) -> bool:
        kind = spec.kind
        if kind == "bool" and not isinstance(value, bool):
            hint = QUOTED_HINT if _reads_as(value, bool) else ""
            self.add(path, f"must be true or false, got {_shown(value)}", hint)
            return False
        if kind == "int" and (isinstance(value, bool) or not isinstance(value, int)):
            hint = QUOTED_HINT if _reads_as(value, int) else ""
            self.add(path, f"must be a whole number, got {_shown(value)}", hint)
            return False
        if kind == "float" and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            self.add(
                path,
                f"must be a finite number, got {_shown(value)}",
                _float_hint(value),
            )
            return False
        if kind == "str" and not isinstance(value, str):
            self.add(path, f"must be text, got {_shown(value)}")
            return False
        if kind == "list" and not isinstance(value, list):
            self.add(
                path, f"must be a list, got {_shown(value)}", _list_hint(spec, value)
            )
            return False
        if kind not in ("bool", "int", "float", "str", "list", "any"):
            raise ValueError(f"schema bug: unknown kind {kind!r} at {path}")
        return True

    def _bounds(self, spec: Field, value: Any, path: str) -> None:
        in_range = True
        if spec.lo is not None and (
            value < spec.lo or (spec.lo_open and value == spec.lo)
        ):
            in_range = False
            self.add(
                path,
                f"must be {'>' if spec.lo_open else '>='} {spec.lo:g}, got {value!r}",
            )
        if spec.hi is not None and (
            value > spec.hi or (spec.hi_open and value == spec.hi)
        ):
            in_range = False
            self.add(
                path,
                f"must be {'<' if spec.hi_open else '<='} {spec.hi:g}, got {value!r}",
            )
        # Out of range is the one problem named: the odd rule's neighbours of a
        # value outside the bounds could be outside them too.
        if spec.odd and in_range and isinstance(value, int):
            problem = odd_size_problem(value)
            if problem:
                self.add(path, problem)
        if (
            spec.pattern
            and isinstance(value, str)
            and not re.search(spec.pattern, value)
        ):
            self.add(
                path, f"{value!r} does not have the required form ({spec.pattern})"
            )

    def _list(self, spec: Field, value: list, path: str) -> list:
        if spec.length is not None and len(value) != spec.length:
            self.add(path, f"must have exactly {spec.length} entries, got {len(value)}")
        if len(value) < spec.min_len:
            entries = "entry" if spec.min_len == 1 else "entries"
            self.add(
                path, f"must have at least {spec.min_len} {entries}, got {len(value)}"
            )
        if spec.item is None:
            return copy.deepcopy(value)
        return [self.node(spec.item, x, f"{path}[{i}]") for i, x in enumerate(value)]

    # ------------------------------------------------------------------ mappings

    def mapping(
        self,
        fields: Mapping[str, Spec],
        value: Any,
        path: str,
        block: Optional[Block] = None,
    ) -> Any:
        """Check a fixed-key mapping: unknown keys, missing keys, then each value."""
        if not isinstance(value, dict):
            self.add(path, f"must be a mapping, got {_shown(value)}")
            return value
        removed = block.removed if block is not None else {}
        unknown_hint = block.unknown_hint if block is not None else ""
        other_keys = block is not None and block.other_keys
        for key in value:
            if key in fields or other_keys:
                continue
            kp = join_path(path, key)
            if key in removed:
                self.add(kp, "was removed", removed[key])
            else:
                hint = (
                    unknown_hint
                    or nearest_hint(key, fields)
                    or (
                        f"allowed here: {_listed(fields)}"
                        if fields
                        else NOTHING_ALLOWED_HINT
                    )
                )
                self.add(kp, "unknown key", hint)
        out: Dict[str, Any] = {}
        for key, spec in fields.items():
            kp = join_path(path, key)
            if key in value:
                out[key] = self.node(spec, value[key], kp)
            else:
                self._absent(spec, kp, out, key, value)
        if other_keys:
            for key in value:
                if key not in fields:
                    out[key] = copy.deepcopy(value[key])
        return out

    def _absent(
        self,
        spec: Spec,
        path: str,
        out: Dict[str, Any],
        key: str,
        block: Mapping[str, Any],
    ) -> None:
        if isinstance(spec, Block):
            if spec.optional:
                return
            self.add(
                path,
                "required section is missing",
                self.missing_hint(spec, path, key, block),
            )
            return
        if isinstance(spec, Tagged):
            self.add(
                path,
                "required entry is missing",
                self.missing_hint(spec, path, key, block),
            )
            return
        if spec.default is UNFILLED:
            return
        if spec.default is not REQUIRED:
            out[key] = copy.deepcopy(spec.default)
            return
        self.add(
            path, "required key is missing", self.missing_hint(spec, path, key, block)
        )

    def node(self, spec: Spec, value: Any, path: str) -> Any:
        if isinstance(spec, Field):
            return self.leaf(spec, value, path)
        if isinstance(spec, Block):
            if spec.values is not None:
                return self._open(spec, value, path)
            out = self.mapping(spec.fields, value, path, spec)
            if isinstance(out, dict):
                for check in spec.checks:
                    self.issues.extend(check(out, path))
            return out
        if isinstance(spec, Tagged):
            return self._tagged(spec, value, path)
        raise ValueError(f"schema bug at {path}: {spec!r}")

    def _open(self, spec: Block, value: Any, path: str) -> Any:
        if not isinstance(value, dict):
            self.add(path, f"must be a mapping, got {_shown(value)}")
            return value
        out: Dict[Any, Any] = {}
        for key, sub in value.items():
            kp = join_path(path, key)
            if spec.keys is not None:
                key = self.leaf(spec.keys, _as_key(spec.keys, key), kp)
            out[key] = self.node(spec.values, sub, kp)
        return out

    def _tagged(self, spec: Tagged, value: Any, path: str) -> Any:
        if value is None and spec.nullable:
            return None
        if not isinstance(value, dict):
            self.add(path, f"must be a mapping, got {_shown(value)}")
            return value
        tp = join_path(path, spec.tag)
        if spec.tag not in value:
            self.add(tp, "required key is missing", f"one of: {_listed(spec.variants)}")
            return copy.deepcopy(value)
        tag = value[spec.tag]
        folded = tag.lower() if isinstance(tag, str) else tag
        if folded not in spec.variants:
            hint = spec.removed.get(folded) or nearest_hint(folded, spec.variants)
            self.add(tp, f"{tag!r} is not one of {_listed(spec.variants)}", hint)
            return copy.deepcopy(value)
        variant = spec.variants[folded]
        if not variant.fields and not spec.common and not variant.unknown_hint:
            # Only the tag is allowed: "allowed here: <tag>" would read as a
            # list of parameters, so say the entry takes none.
            variant = dataclasses.replace(
                variant, unknown_hint=no_parameters_hint(folded)
            )
        fields = {spec.tag: Field("str"), **spec.common, **variant.fields}
        out = self.mapping(fields, {**value, spec.tag: folded}, path, variant)
        if isinstance(out, dict):
            for check in variant.checks:
                self.issues.extend(check(out, path))
        return out


QUOTED_HINT = "quoted in YAML? write it without quotes"


def _reads_as(value: Any, kind: type) -> bool:
    """Whether text ``value`` is what YAML reads as ``kind`` once its quotes go."""
    if not isinstance(value, str):
        return False
    try:
        read = yaml.safe_load(value)
    except yaml.YAMLError:
        return False
    if kind is float:
        return isinstance(read, (int, float)) and not isinstance(read, bool)
    if kind is int:
        return isinstance(read, int) and not isinstance(read, bool)
    return isinstance(read, kind)


# PyYAML resolves floats by the YAML 1.1 rule: e-notation is a number only with a
# decimal point in the mantissa and a sign on the exponent, so a hand-typed
# ``1e-5`` or ``1.0e5`` is text while ``1.0e-5`` and ``1.0e+5`` are numbers.
# ASCII digits only, as in the YAML rule (``\d`` would match other scripts).
_E_NOTATION = re.compile(r"([-+]?)([0-9]*)(\.[0-9]*)?([eE])([-+]?)([0-9]+)")


def _yaml_number_spelling(text: str) -> Optional[str]:
    """How to write ``text`` so YAML reads it as the number Python reads in it.

    For text that Python's ``float`` reads as a finite number and YAML reads as
    text: e-notation gains its decimal point and exponent sign (``1e-5`` becomes
    ``1.0e-5``, ``1E5`` becomes ``1.0E+5``); any other spelling becomes the
    number's own (``+.5`` becomes ``0.5``). None when ``float`` reads no finite
    number in ``text``.
    """
    try:
        number = float(text)
    except ValueError:
        return None
    if not math.isfinite(number):
        return None
    match = _E_NOTATION.fullmatch(text.strip()) or _E_NOTATION.fullmatch(repr(number))
    if match is None:
        return repr(number)
    sign, whole, fraction, e, exponent_sign, exponent = match.groups()
    return f"{sign}{whole or '0'}{fraction or '.0'}{e}{exponent_sign or '+'}{exponent}"


def _float_hint(value: Any) -> str:
    """The hint for ``value`` refused as a float: a quoted number, a number YAML
    reads as text (with the spelling it reads), or nothing."""
    if _reads_as(value, float):
        return QUOTED_HINT
    spelling = _yaml_number_spelling(value) if isinstance(value, str) else None
    return f"YAML reads it as text: write {spelling}" if spelling is not None else ""


def _list_hint(spec: Field, value: Any) -> str:
    """The hint for a bare ``value`` where the list ``spec`` belongs.

    A list of fixed length two or more names how many entries it needs, with a
    placeholder for each: the one value given cannot say which entry it is or what
    the others are. Any other list wraps the value as its one item, written so
    YAML reads the item's kind. Empty when ``value`` is no scalar.
    """
    if not isinstance(value, (str, int, float)):
        return ""
    if spec.length is not None and spec.length >= 2:
        placeholders = ", ".join(["value"] * spec.length)
        return f"write it as a list of exactly {spec.length} entries: [{placeholders}]"
    return f"write it as a list: [{_item_text(spec.item, value)}]"


# The number kinds a list item can be (no schema list holds true/false).
_NUMBER_KINDS = {"int": int, "float": float}


def _item_text(item: Optional[Spec], value: Any) -> str:
    """``value`` written as the one item of a list hint, so YAML reads the item's kind.

    A quoted number loses its quotes (``'50'`` becomes ``50``) and a
    number YAML reads as text gets its YAML spelling (``1e-5`` becomes ``1.0e-5``),
    so the list the hint names is accepted as written. Any other value is shown as
    YAML writes it.
    """
    if isinstance(item, Field) and isinstance(value, str):
        kind = _NUMBER_KINDS.get(item.kind)
        if kind is not None and _reads_as(value, kind):
            return _yaml_inline(yaml.safe_load(value))
        if item.kind == "float":
            spelling = _yaml_number_spelling(value)
            if spelling is not None:
                return spelling
    return _yaml_inline(value)


def _as_key(spec: Field, key: Any) -> Any:
    """An open-mapping key as its declared kind: a camera number written "2" is 2."""
    if (
        spec.kind == "int"
        and isinstance(key, str)
        and re.fullmatch(r"\d+", key.strip())
    ):
        return int(key)
    return key


def _missing_hint(spec: Field, key: str, block: Mapping[str, Any]) -> str:
    """The hint for a required key that is absent from ``block`` (as written).

    A required key has no default, so the template value is named as what a fresh
    config writes, never as the right value for this config. For an enumerated key
    the allowed values come first: the right one depends on the data (a container
    image_format needs its own image_type), which the schema cannot see. A key with
    a ``fitted_template`` is hinted with the value that fits the rest of ``block``
    when the template value would be refused there.
    """
    if spec.template is NO_TEMPLATE:
        return ""
    fitted = spec.fitted_template(block) if spec.fitted_template else None
    if fitted is not None:
        value, reason = fitted
        return f"add '{key}: {_yaml_inline(value)}', {reason}"
    written = f"'{key}: {_yaml_inline(spec.template)}'"
    if spec.choices:
        return (
            f"add {key} set to one of {_listed(_named_choices(spec))}; "
            f"a fresh config has {written}"
        )
    return f"add {written}, the value a fresh config has"


def _yaml_inline(value: Any) -> str:
    """``value`` as one line of YAML flow style, for a hint."""
    text = yaml.safe_dump(value, default_flow_style=True, width=10_000).strip()
    return text.removesuffix("...").strip()


def run(schema: Block, doc: Any) -> Tuple[Any, List[Issue]]:
    """Validate ``doc`` against ``schema``: the normalised document and every issue.

    The input is never modified. A document that is not a mapping (an empty file
    reads as None) is one issue at ``<root>``, not one per missing section.
    """
    validator = Validator()
    if not isinstance(doc, dict):
        what = "the file is empty" if doc is None else f"got {_shown(doc)}"
        validator.add("", f"must be a mapping of config sections ({what})")
        return doc, validator.issues
    out = validator.node(schema, doc, "")
    return out, validator.issues
