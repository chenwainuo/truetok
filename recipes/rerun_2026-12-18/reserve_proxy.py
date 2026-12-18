#!/usr/bin/env python3
"""Pass-through proxy that gives llama-server the same thinking-answer reserve other
board engines get natively (--thinking-answer-reserve 512): for each chat request it
sets thinking_budget_tokens = max_tokens - RESERVE. Everything else is forwarded byte-for-byte."""
import http.client, json, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UP_HOST, UP_PORT = "127.0.0.1", int(os.environ.get("UPSTREAM_PORT", "8081"))
RESERVE = int(os.environ.get("RESERVE", "512"))
# llama-server accepts thinking_budget_tokens / reasoning_budget_tokens; tabbyAPI accepts reasoning_budget_tokens.
FIELD = os.environ.get("BUDGET_FIELD", "reasoning_budget_tokens")

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def _fwd(self, method):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else b""
        if method == "POST" and self.path.rstrip("/").endswith("/chat/completions") and body:
            try:
                req = json.loads(body)
                mt = req.get("max_completion_tokens") or req.get("max_tokens")
                if isinstance(mt, int) and mt > RESERVE and FIELD not in req:
                    req[FIELD] = mt - RESERVE
                    body = json.dumps(req).encode()
            except Exception:
                pass
        c = http.client.HTTPConnection(UP_HOST, UP_PORT, timeout=3600)
        hdrs = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length", "connection")}
        hdrs["Content-Length"] = str(len(body))
        c.request(method, self.path, body=body, headers=hdrs)
        r = c.getresponse()
        self.send_response(r.status)
        for k, v in r.getheaders():
            if k.lower() not in ("transfer-encoding", "connection", "content-length"):
                self.send_header(k, v)
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()
        while True:
            chunk = r.read1(65536) if hasattr(r, "read1") else r.read(4096)
            if not chunk:
                break
            self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk)); self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()
        self.close_connection = True
    def do_GET(self): self._fwd("GET")
    def do_POST(self): self._fwd("POST")

if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1] if len(sys.argv) > 1 else 8080)), H).serve_forever()
