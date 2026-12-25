class Match:
    def group(self, *args):
        if not args:
            return self.string
        if len(args) == 1:
            return self.string
        return tuple(iter([self.string]))

    def __getitem__(self, group):
        if self.lastindex is None:
            return None
        return self.string

    def groups(self, default=None):
        # Neither the number nor the positions of unmatched captures are
        # known. Do not give the summary tuple two precise positions.
        return tuple(iter([self.string, default]))

    def groupdict(self, default=None):
        return {str(self.re.pattern): value for value in (self.string, default)}

    def start(self, group=0):
        return self.pos

    def end(self, group=0):
        return self.endpos

    def span(self, group=0):
        return (self.pos, self.endpos)

    def expand(self, template):
        return template

    @classmethod
    def __class_getitem__(cls, item):
        return cls


class Pattern:
    def match(self, string, pos=0, endpos=None):
        m = Match()
        m.re = self
        m.string = string
        m.pos = pos
        m.endpos = endpos if endpos is not None else len(string)
        m.lastindex = 0
        m.lastgroup = None
        return m

    def fullmatch(self, string, pos=0, endpos=None):
        m = Match()
        m.re = self
        m.string = string
        m.pos = pos
        m.endpos = endpos if endpos is not None else len(string)
        m.lastindex = 0
        m.lastgroup = None
        return m

    def search(self, string, pos=0, endpos=None):
        m = Match()
        m.re = self
        m.string = string
        m.pos = pos
        m.endpos = endpos if endpos is not None else len(string)
        m.lastindex = 0
        m.lastgroup = None
        return m

    def findall(self, string, pos=0, endpos=None):
        results = []
        results.append(string)
        results.append(tuple(iter([string])))
        return results

    def finditer(self, string, pos=0, endpos=None):
        m = Match()
        m.re = self
        m.string = string
        m.pos = pos
        m.endpos = endpos if endpos is not None else len(string)
        m.lastindex = 0
        m.lastgroup = None
        return [m]

    def split(self, string, maxsplit=0):
        results = []
        results.append(string)
        results.append(None)
        return results

    def sub(self, repl, string, count=0):
        if callable(repl):
            m = Match()
            m.re = self
            m.string = string
            m.pos = 0
            m.endpos = len(string)
            m.lastindex = 0
            m.lastgroup = None
            return repl(m)
        if isinstance(repl, (str, bytes, bytearray)):
            return repl

    def subn(self, repl, string, count=0):
        if callable(repl):
            m = Match()
            m.re = self
            m.string = string
            m.pos = 0
            m.endpos = len(string)
            m.lastindex = 0
            m.lastgroup = None
            return (repl(m), 1)
        if isinstance(repl, (str, bytes, bytearray)):
            return (repl, 1)
        return (string, 1)

    @classmethod
    def __class_getitem__(cls, item):
        return cls


def compile(pattern, flags=0):
    p = Pattern()
    p.pattern = pattern
    p.flags = flags
    p.groups = 0
    p.groupindex = {}
    return p


def match(pattern, string, flags=0):
    p = Pattern()
    p.pattern = pattern
    p.flags = flags
    p.groups = 0
    p.groupindex = {}
    m = Match()
    m.re = p
    m.string = string
    m.pos = 0
    m.endpos = len(string)
    m.lastindex = 0
    m.lastgroup = None
    return m


def fullmatch(pattern, string, flags=0):
    p = Pattern()
    p.pattern = pattern
    p.flags = flags
    p.groups = 0
    p.groupindex = {}
    m = Match()
    m.re = p
    m.string = string
    m.pos = 0
    m.endpos = len(string)
    m.lastindex = 0
    m.lastgroup = None
    return m


def search(pattern, string, flags=0):
    p = Pattern()
    p.pattern = pattern
    p.flags = flags
    p.groups = 0
    p.groupindex = {}
    m = Match()
    m.re = p
    m.string = string
    m.pos = 0
    m.endpos = len(string)
    m.lastindex = 0
    m.lastgroup = None
    return m


def findall(pattern, string, flags=0):
    results = []
    results.append(string)
    results.append(tuple(iter([string])))
    return results


def finditer(pattern, string, flags=0):
    p = Pattern()
    p.pattern = pattern
    p.flags = flags
    p.groups = 0
    p.groupindex = {}
    m = Match()
    m.re = p
    m.string = string
    m.pos = 0
    m.endpos = len(string)
    m.lastindex = 0
    m.lastgroup = None
    return [m]


def split(pattern, string, maxsplit=0, flags=0):
    results = []
    results.append(string)
    results.append(None)
    return results


def sub(pattern, repl, string, count=0, flags=0):
    if callable(repl):
        p = Pattern()
        p.pattern = pattern
        p.flags = flags
        p.groups = 0
        p.groupindex = {}
        m = Match()
        m.re = p
        m.string = string
        m.pos = 0
        m.endpos = len(string)
        m.lastindex = 0
        m.lastgroup = None
        return repl(m)
    if isinstance(repl, (str, bytes, bytearray)):
        return repl


def subn(pattern, repl, string, count=0, flags=0):
    if callable(repl):
        p = Pattern()
        p.pattern = pattern
        p.flags = flags
        p.groups = 0
        p.groupindex = {}
        m = Match()
        m.re = p
        m.string = string
        m.pos = 0
        m.endpos = len(string)
        m.lastindex = 0
        m.lastgroup = None
        return (repl(m), 1)
    if isinstance(repl, (str, bytes, bytearray)):
        return (repl, 1)
    return (string, 1)


def escape(pattern):
    return pattern


def purge():
    return None


IGNORECASE = I = 2
LOCALE = L = 4
MULTILINE = M = 8
DOTALL = S = 16
UNICODE = U = 32
VERBOSE = X = 64
ASCII = A = 256


class error(Exception):
    pass
