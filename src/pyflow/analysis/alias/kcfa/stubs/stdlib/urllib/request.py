"""Bundled stub for ``urllib.request``."""


class Request:
    def __init__(
        self,
        url,
        data=None,
        headers=None,
        origin_req_host=None,
        unverifiable=False,
        method=None,
    ):
        self.full_url = url
        self.data = data
        self.headers = dict(headers) if headers is not None else {}
        self.origin_req_host = origin_req_host
        self.unverifiable = unverifiable
        self.method = method or ("POST" if data is not None else "GET")

    def add_header(self, key, val):
        self.headers[key] = val

    def get_header(self, header_name, default=None):
        return self.headers.get(header_name, default)

    def get_full_url(self):
        return self.full_url

    def get_method(self):
        return self.method


class _Response:
    def read(self, amt=None):
        return self._data

    def readline(self, limit=-1):
        return self._data

    def readlines(self, hint=-1):
        return [self._data]

    def geturl(self):
        return self.url

    def info(self):
        return self.headers

    def getcode(self):
        return self.status

    def close(self):
        pass

    def __iter__(self):
        return iter([self._data])

    def __next__(self):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, exc_type=None, exc=None, tb=None):
        self.close()
        return False


class BaseHandler:
    def add_parent(self, parent):
        self.parent = parent


class HTTPHandler(BaseHandler):
    pass


class HTTPSHandler(BaseHandler):
    pass


class ProxyHandler(BaseHandler):
    def __init__(self, proxies=None):
        self.proxies = proxies if proxies is not None else {}


def _no_response(request):
    return None


class OpenerDirector:
    def __init__(self):
        self.handlers = []

    def add_handler(self, handler):
        self.handlers.append(handler)
        handler.add_parent(self)

    def open(self, fullurl, data=None, timeout=None):
        if isinstance(fullurl, Request):
            request = fullurl
        else:
            req_cls = Request
            request = object.__new__(req_cls)
            request.full_url = fullurl
            request.data = data
            request.headers = {}
            request.origin_req_host = None
            request.unverifiable = False
            request.method = "POST" if data is not None else "GET"
        payload = data if data is not None else getattr(request, "data", b"")
        req_headers = getattr(request, "headers", None)
        response = _Response()
        response.url = getattr(request, "full_url", request)
        response._data = payload if payload is not None else b""
        response.headers = dict(req_headers) if req_headers is not None else {}
        response.status = 200
        response.code = 200
        # The URL scheme and first handler returning a response may be
        # unknown. Preserve each supported hook's possible return value.
        for handler in self.handlers:
            for name in ("default_open", "http_open", "https_open", "unknown_open"):
                candidate = getattr(handler, name, _no_response)(request)
                if candidate is not None:
                    response = candidate
        return response


def build_opener(*handlers):
    opener = OpenerDirector()
    for handler in handlers:
        if isinstance(handler, type):
            handler = handler()
        opener.add_handler(handler)
    return opener


_default_opener = OpenerDirector()


def install_opener(opener):
    global _default_opener
    _default_opener = opener


def urlopen(
    url, data=None, timeout=None, *, cafile=None, capath=None, cadefault=False, context=None
):
    if isinstance(url, Request):
        request = url
    else:
        req_cls = Request
        request = object.__new__(req_cls)
        request.full_url = url
        request.data = data
        request.headers = {}
        request.origin_req_host = None
        request.unverifiable = False
        request.method = "POST" if data is not None else "GET"
    payload = data if data is not None else getattr(request, "data", b"")
    req_headers = getattr(request, "headers", None)
    response = _Response()
    response.url = getattr(request, "full_url", request)
    response._data = payload if payload is not None else b""
    response.headers = dict(req_headers) if req_headers is not None else {}
    response.status = 200
    response.code = 200
    # The URL scheme and first handler returning a response may be
    # unknown. Preserve each supported hook's possible return value.
    for handler in _default_opener.handlers:
        for name in ("default_open", "http_open", "https_open", "unknown_open"):
            candidate = getattr(handler, name, _no_response)(request)
            if candidate is not None:
                response = candidate
    return response


def _default_response(url, data):
    target_url = getattr(url, "full_url", url)
    payload = data if data is not None else getattr(url, "data", b"")
    headers = getattr(url, "headers", None)
    response = _Response()
    response.url = target_url
    response._data = payload if payload is not None else b""
    response.headers = dict(headers) if headers is not None else {}
    response.status = 200
    response.code = 200
    return response


def urlretrieve(url, filename=None, reporthook=None, data=None):
    if reporthook is not None:
        reporthook(0, 1024, 1024)
    return (filename or "", {})


def pathname2url(pathname):
    return str(pathname)


def url2pathname(url):
    return str(url)
