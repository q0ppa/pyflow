class JSONDecodeError(ValueError):
    def __init__(self, msg, doc, pos):
        self.msg = msg
        self.doc = doc
        self.pos = pos


class JSONEncoder:
    def __init__(
        self,
        skipkeys=False,
        ensure_ascii=True,
        check_circular=True,
        allow_nan=True,
        sort_keys=False,
        indent=None,
        separators=None,
        default=None,
    ):
        self.skipkeys = skipkeys
        self.ensure_ascii = ensure_ascii
        self.check_circular = check_circular
        self.allow_nan = allow_nan
        self.sort_keys = sort_keys
        self.indent = indent
        self.separators = separators
        if default is not None:
            self.default = default

    def default(self, o):
        return o

    def encode(self, o):
        fallback = self.default(o)
        stack = [o, fallback]
        while stack:
            cur = stack.pop()
            if isinstance(cur, dict):
                for key in cur:
                    child = cur[key]
                    self.default(child)
                    stack.append(child)
            if isinstance(cur, (list, tuple)):
                for child in cur:
                    self.default(child)
                    stack.append(child)
        return str(fallback)

    def iterencode(self, o):
        return [self.encode(o)]


class JSONDecoder:
    def __init__(
        self,
        object_hook=None,
        parse_float=None,
        parse_int=None,
        parse_constant=None,
        strict=True,
        object_pairs_hook=None,
    ):
        self.object_hook = object_hook
        self.parse_float = parse_float
        self.parse_int = parse_int
        self.parse_constant = parse_constant
        self.strict = strict
        self.object_pairs_hook = object_pairs_hook

    def decode(self, s):
        # One abstract element cell joins possible JSON values. Arrays and
        # objects point back into that cell, so nesting needs no depth cutoff.
        text = str(s)
        values = [text, None, True, False, len(text), float(text)]
        parse_float = self.parse_float
        if parse_float is not None:
            values.append(parse_float(text))
        parse_int = self.parse_int
        if parse_int is not None:
            values.append(parse_int(text))
        parse_constant = self.parse_constant
        if parse_constant is not None:
            values.append(parse_constant(text))
        array = []
        data = {}
        for item in values:
            array.append(item)
            data[text] = item
        values.append(array)
        values.append(data)
        object_pairs_hook = self.object_pairs_hook
        if object_pairs_hook is not None:
            pairs = []
            for item in values:
                pairs.append((text, item))
            values.append(object_pairs_hook(pairs))
        object_hook = self.object_hook
        if object_hook is not None:
            values.append(object_hook(data))
        return next(iter(values))

    def raw_decode(self, s, idx=0):
        return self.decode(s), len(s)


def loads(
    s,
    cls=None,
    object_hook=None,
    parse_float=None,
    parse_int=None,
    parse_constant=None,
    object_pairs_hook=None,
    strict=True,
):
    if cls is not None:
        if cls is not JSONDecoder:
            decoder = cls(
                object_hook=object_hook,
                parse_float=parse_float,
                parse_int=parse_int,
                parse_constant=parse_constant,
                strict=strict,
                object_pairs_hook=object_pairs_hook,
            )
            return cls.decode(decoder, s)
    # Inlined per call site (no 2-hop JSONDecoder.__init__/decode funnel).
    text = str(s)
    values = [text, None, True, False, len(text), float(text)]
    if parse_float is not None:
        values.append(parse_float(text))
    if parse_int is not None:
        values.append(parse_int(text))
    if parse_constant is not None:
        values.append(parse_constant(text))
    array = []
    data = {}
    for item in values:
        array.append(item)
        data[text] = item
    values.append(array)
    values.append(data)
    if object_pairs_hook is not None:
        pairs = []
        for item in values:
            pairs.append((text, item))
        values.append(object_pairs_hook(pairs))
    if object_hook is not None:
        values.append(object_hook(data))
    return next(iter(values))


def dumps(
    obj,
    skipkeys=False,
    ensure_ascii=True,
    check_circular=True,
    allow_nan=True,
    cls=None,
    indent=None,
    separators=None,
    default=None,
    sort_keys=False,
):
    if cls is not None:
        if cls is not JSONEncoder:
            encoder = cls(
                skipkeys=skipkeys,
                ensure_ascii=ensure_ascii,
                check_circular=check_circular,
                allow_nan=allow_nan,
                sort_keys=sort_keys,
                indent=indent,
                separators=separators,
                default=default,
            )
            return cls.encode(encoder, obj)
    # Inlined per call site (no 2-hop JSONEncoder.__init__/encode funnel).
    if default is not None:
        fallback = default(obj)
        stack = [obj, fallback]
        while stack:
            cur = stack.pop()
            if isinstance(cur, dict):
                for key in cur:
                    child = cur[key]
                    default(child)
                    stack.append(child)
            if isinstance(cur, (list, tuple)):
                for child in cur:
                    default(child)
                    stack.append(child)
        return str(fallback)
    return str(obj)


def load(
    fp,
    cls=None,
    object_hook=None,
    parse_float=None,
    parse_int=None,
    parse_constant=None,
    object_pairs_hook=None,
    strict=True,
):
    s = fp.read()
    if cls is not None:
        if cls is not JSONDecoder:
            decoder = cls(
                object_hook=object_hook,
                parse_float=parse_float,
                parse_int=parse_int,
                parse_constant=parse_constant,
                strict=strict,
                object_pairs_hook=object_pairs_hook,
            )
            return cls.decode(decoder, s)
    # Inlined per call site (no 2-hop load -> loads -> decode funnel).
    text = str(s)
    values = [text, None, True, False, len(text), float(text)]
    if parse_float is not None:
        values.append(parse_float(text))
    if parse_int is not None:
        values.append(parse_int(text))
    if parse_constant is not None:
        values.append(parse_constant(text))
    array = []
    data = {}
    for item in values:
        array.append(item)
        data[text] = item
    values.append(array)
    values.append(data)
    if object_pairs_hook is not None:
        pairs = []
        for item in values:
            pairs.append((text, item))
        values.append(object_pairs_hook(pairs))
    if object_hook is not None:
        values.append(object_hook(data))
    return next(iter(values))


def dump(
    obj,
    fp,
    skipkeys=False,
    ensure_ascii=True,
    check_circular=True,
    allow_nan=True,
    cls=None,
    indent=None,
    separators=None,
    default=None,
    sort_keys=False,
):
    if cls is not None:
        if cls is not JSONEncoder:
            encoder = cls(
                skipkeys=skipkeys,
                ensure_ascii=ensure_ascii,
                check_circular=check_circular,
                allow_nan=allow_nan,
                sort_keys=sort_keys,
                indent=indent,
                separators=separators,
                default=default,
            )
            s = cls.encode(encoder, obj)
        elif default is not None:
            fallback = default(obj)
            stack = [obj, fallback]
            while stack:
                cur = stack.pop()
                if isinstance(cur, dict):
                    for key in cur:
                        child = cur[key]
                        default(child)
                        stack.append(child)
                if isinstance(cur, (list, tuple)):
                    for child in cur:
                        default(child)
                        stack.append(child)
            s = str(fallback)
        else:
            s = str(obj)
    elif default is not None:
        fallback = default(obj)
        stack = [obj, fallback]
        while stack:
            cur = stack.pop()
            if isinstance(cur, dict):
                for key in cur:
                    child = cur[key]
                    default(child)
                    stack.append(child)
            if isinstance(cur, (list, tuple)):
                for child in cur:
                    default(child)
                    stack.append(child)
        s = str(fallback)
    else:
        s = str(obj)
    fp.write(s)
    return None
